"""Bimanual crate-rim repair with articulated hands and independent collision audit.

Every output is a candidate. A separate interpolation audit and visual review
are required; this is kinematic fitting, not a dynamic grasp certificate.
"""
import argparse
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import minimize, lsq_linear, least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from scipy.ndimage import gaussian_filter1d

from fit_demo_dreamcontrol_hands import belongs, kin, write
from demo_ground_clearance import lowest_point,ground_height,near_ground_points
from demo_box_separation import stable_contacts
from demo_merit_refinement import refine_merit
from demo_feasible_slsqp import minimize_until_feasible
from demo_grasp_contacts import gravity_supported


def run(source, destination, only_frame=None, frame_range=None, fixed_start=False):
    if fixed_start and frame_range is None:raise ValueError('Fixed start requires a bounded segment')
    destination.mkdir(parents=True, exist_ok=False)
    for name in ['scene.xml', 'scene_parameters.json', 'retarget_receipt.json',
                 'human_parameters.npz', 'g1_motion.npz', 'object_motion.npz',
                 'hand_model.json', 'manual_path_edits.json', 'object_scene_audit.json', 'approach_wrist_targets.npz']:
        if (source/name).exists():
            shutil.copy2(source/name, destination/name)
    (destination/'environment').symlink_to((source/'environment').resolve(), target_is_directory=True)
    shutil.copy2(source.parent/'shared_scene.json', destination.parent/'shared_scene.json')
    shutil.copy2(__file__, destination/'repair_source.py')
    m = mujoco.MjModel.from_xml_path(str(destination/'scene.xml'))
    m.opt.disableflags = 0
    # The enlarged detection margins below amplify convex-query error at the
    # default 1e-6 tolerance: a 0.49um penetration was reported as 0.0005um.
    # Resolve contacts more accurately than the unchanged 1e-8 clearance gate.
    m.opt.ccd_tolerance = 1e-10
    m.opt.ccd_iterations = max(m.opt.ccd_iterations, 200)
    m.geom_margin[:] = .008
    m.pair_margin[:] = .008
    d = mujoco.MjData(m)
    midpoint_data = mujoco.MjData(m)
    interpolation_velocity = np.zeros(m.nv)
    motion = dict(np.load(source/'g1_motion.npz'))
    objects = dict(np.load(source/'object_motion.npz'))
    q = motion['qpos'].copy()
    clip=int(source.name.removeprefix('clip'))
    settings=json.loads((source/'manual_path_edits.json').read_text())
    held_grasp=None
    # This rim grasp loses support under the tested 0.1-mm wrist drift.
    # Preserve its relative pose tightly and still check geometry and gravity.
    held_position_tolerance=1e-6
    held_rotation_tolerance=1e-6
    if settings.get('bimanual_grasp_candidate'):
        held_path=Path(settings['bimanual_grasp_candidate']);held_grasp=json.loads(held_path.read_text());shutil.copy2(held_path,destination/'bimanual_grasp_candidate.json')
    collision_weight=1e8 if held_grasp else 1e6
    approach=np.load(source/'approach_wrist_targets.npz') if (source/'approach_wrist_targets.npz').exists() else None
    if settings.get('source_task') == 'floor pickup, tabletop placement, release':
        audit=json.loads((source/'object_scene_audit.json').read_text())
        if audit['max_penetration_m']>1e-8:
            raise RuntimeError('Object path intersects environment; repair it before fitting the robot')
    support_path=Path(settings.get('support_reference',str(source.parents[1]/'demo_reconstruction_v12_manual12/clip03')))
    support_reference=np.load(support_path/'g1_motion.npz')['qpos']
    human=np.load(source/'human_parameters.npz')
    meta=json.loads((source/'retarget_receipt.json').read_text())
    observed_joints=human['incam_joints_smpl24']@np.array(meta['camera_to_robotworld_rotation']).T*meta['human_to_robot_scale']+meta['camera_position']
    approach_start=settings.get('approach_start',90);contact_frame=settings.get('contact_frame',140)
    independent=settings.get('independent_frames',False)
    original = q.copy()
    if only_frame is None:
        original[:, 7:] = gaussian_filter1d(original[:, 7:], 2., axis=0)
        original[:, :3] = gaussian_filter1d(original[:, :3], 2., axis=0)
    body = lambda name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    feet = [body(s+'_ankle_roll_link') for s in ['left', 'right']]
    d.qpos[:]=support_reference[0];kin(m,d)
    ankle_xy_offset=d.xpos[feet,:2].copy()-observed_joints[0,[7,8],:2]
    wrist = body('right_wrist_yaw_link')
    left_wrist = body('left_wrist_yaw_link')
    pelvis = body('pelvis')
    torso=body('torso_link')
    oid = body('demo_object')
    robot = [belongs(m, int(b), pelvis) for b in m.geom_bodyid]
    joints = [j for j in range(1, m.njnt)
              if True]
    active = np.r_[np.arange(6), [m.jnt_dofadr[j] for j in joints]].astype(int)
    dim = len(active)
    j1 = np.zeros((3, m.nv))
    j2 = j1.copy()
    rotj = j1.copy()
    difference = np.zeros(m.nv)
    direction = np.array([-.8115167, .58432922, 0.])
    grip_rotation = np.column_stack((direction, np.cross([0, 0, 1], direction), [0, 0, 1]))
    grasp_paths=[parent/'demo_dreamcontrol_grasp_geometry2/rail_enclosure_axisz.json' for parent in source.parents]
    grasp_path=next((path for path in grasp_paths if path.exists()),None)
    if grasp_path is None:raise FileNotFoundError('Missing canonical rail grasp beside reconstruction roots')
    grasp=json.loads(grasp_path.read_text())['best']
    grip_offset=np.array(grasp['object_center_in_wrist'])
    left_offset=grip_offset*np.array([1,-1,1])
    if held_grasp:grip_offset=np.zeros(3);left_offset=np.zeros(3)
    dimensions=np.array(json.loads((source/'scene_parameters.json').read_text())['object']['dimensions'])
    finger_joints=list(range(23,30))+list(range(37,44))
    kin(m,d);floor_z=ground_height(m,d)
    ground_geoms=[g for g in range(m.ngeom) if robot[g] and m.geom_contype[g]]
    rail=max([g for g in range(m.ngeom) if m.geom_bodyid[g]==oid and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX and m.geom_size[g,0]>.1 and m.geom_pos[g,1]>0],key=lambda g:m.geom_pos[g,2])
    contact_rails=[rail,rail]
    if settings.get('grasp_layout')=='side_rims':
        contact_rails=[max([g for g in range(m.ngeom) if m.geom_bodyid[g]==oid and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX and m.geom_size[g,1]>.1 and sign*m.geom_pos[g,0]>0],key=lambda g:m.geom_pos[g,2]) for sign in [-1,1]]
    digit_parts=[]
    for side in ['right','left']:
        for digit in ['thumb','index','middle']:
            parts=[]
            for g in ground_geoms:
                name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])) or ''
                if not name.startswith(side+'_hand_'+digit):continue
                if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
                    mesh=m.geom_dataid[g];v=m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh]+m.mesh_vertnum[mesh]]
                    parts.append((g,v[ConvexHull(v).vertices].copy()))
                elif m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
                    grid=np.linspace(-1,1,5);v=np.array(np.meshgrid(grid,grid,grid)).reshape(3,-1).T;v=v[np.max(np.abs(v),axis=1)==1]*m.geom_size[g];parts.append((g,v))
            digit_parts.append(parts)
    digit_gaps=[]
    side_contact_error=0.
    # A deeply embedded slab pose has two possible escape directions. Seed above it.
    for f in range(len(original)):
        d.qpos[:]=original[f];kin(m,d)
        bottom=min(lowest_point(m,d,g)[2] for g in ground_geoms)
        if bottom<floor_z:original[f,2]+=floor_z+.001-bottom
    rows_out = []
    if only_frame is not None and frame_range is not None:
        raise ValueError('Choose a pose or a trajectory segment, not both')
    frames = [only_frame] if only_frame is not None else range(settings.get("repair_start_frame",0),len(q))
    if frame_range is not None:
        start, end = frame_range
        if not (0 <= start < len(q) and 0 <= end < len(q)):
            raise ValueError('Segment endpoints outside motion')
        frames = range(start, end + (1 if end >= start else -1), 1 if end >= start else -1)
        # Preserve the validated boundary pose exactly as the initializer.
        original[start] = q[start]
    previous_frame = None
    for f in frames:
        d.qpos[:] = support_reference[f]
        d.mocap_pos[0] = objects['position'][f]
        d.mocap_quat[0] = objects['quaternion_wxyz'][f]
        kin(m, d)
        foot_positions = d.xpos[feet].copy()
        if held_grasp:
            # Follow observed ankle displacement, not discontinuities introduced
            # by the older robot retarget. Retain its initial embodiment offset.
            foot_positions[:,:2]=observed_joints[f,[7,8],:2]+ankle_xy_offset
        # Manual stance correction: place the right foot 10 cm outward
        # so the crouched knee does not occupy the reaching arm's corridor.
        if clip in [5,6]:foot_positions[1, :2] += [.06, .08]
        stance_adjustment=np.asarray(settings.get('stance_adjustment_xy_m',[[0.,0.],[0.,0.]]),dtype=float)
        if stance_adjustment.shape!=(2,2) or not np.isfinite(stance_adjustment).all():raise ValueError('Invalid stance adjustment')
        foot_positions[:,:2]+=stance_adjustment
        foot_rotations = d.xmat[feet].reshape(2, 3, 3).copy()
        for index, foot in enumerate(feet):
            bottoms = []
            for g in range(m.ngeom):
                if not belongs(m,int(m.geom_bodyid[g]),foot) or not m.geom_contype[g]:continue
                Rg=d.geom_xmat[g].reshape(3,3);center=d.geom_xpos[g]
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                    bottoms.append(center[2]-np.abs(Rg[2])@m.geom_size[g])
                elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mesh=m.geom_dataid[g];start=m.mesh_vertadr[mesh];count=m.mesh_vertnum[mesh]
                    bottoms.append(np.min(m.mesh_vert[start:start+count]@Rg[2]+center[2]))
            # Match the existing 1 mm ground-clearance constraint instead of
            # asking the foot target to sit 0.9 mm inside that clearance band.
            if bottoms:foot_positions[index,2] -= min(bottoms)-(floor_z+.001)
            if held_grasp:
                # Preserve the planted heading without inheriting tilted soles
                # from the older retarget. Recompute height from actual geometry.
                old_rotation=d.xmat[foot].reshape(3,3)
                heading=np.arctan2(old_rotation[1,0],old_rotation[0,0])
                flat=Rotation.from_euler('z',heading).as_matrix();relative_bottom=[]
                for g in ground_geoms:
                    if not belongs(m,int(m.geom_bodyid[g]),foot):continue
                    if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
                        mesh=m.geom_dataid[g];start=m.mesh_vertadr[mesh];count=m.mesh_vertnum[mesh];points=m.mesh_vert[start:start+count]
                    elif m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
                        points=(np.indices((2,2,2)).reshape(3,-1).T*2-1)*m.geom_size[g]
                    else:continue
                    local=(points@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]-d.xpos[foot])@old_rotation
                    relative_bottom.append(float((local@flat.T)[:,2].min()))
                if relative_bottom:foot_positions[index,2]=floor_z+.001-min(relative_bottom)
                foot_rotations[index]=flat
        d.qpos[:]=original[f];kin(m,d)
        yaw=Rotation.from_quat(support_reference[f,[4,5,6,3]]).as_euler('xyz')[2]
        unused_offset=np.array([-.15*np.cos(yaw)-.13*np.sin(yaw),-.15*np.sin(yaw)+.13*np.cos(yaw),.08]) if clip in [3,4] else np.array([-.08*np.cos(yaw)-.18*np.sin(yaw),-.08*np.sin(yaw)+.18*np.cos(yaw),-.22])
        initial_grip = d.xpos[wrist] + d.xmat[wrist].reshape(3, 3) @ grip_offset
        initial_rotation = d.xmat[wrist].reshape(3, 3).copy()
        release_start=settings.get('release_start',len(q))
        release_end=settings.get('release_end',len(q)+1)
        release=float(np.clip((f-release_start)/max(1,release_end-release_start),0,1))
        release=release*release*(3-2*release)
        contact = f >= contact_frame and f < release_start
        joints=[j for j in range(1,m.njnt) if not (held_grasp and contact and j in finger_joints)]
        active=np.r_[np.arange(6),[m.jnt_dofadr[j] for j in joints]].astype(int);dim=len(active)
        blend = float(np.clip((f-approach_start)/(contact_frame-approach_start), 0, 1));blend = blend*blend*(3-2*blend)
        blend *= 1-release
        object_rotation=Rotation.from_quat(objects['quaternion_wxyz'][f,[1,2,3,0]]).as_matrix()
        lift_blend=float(np.clip((objects['position'][f,2]-dimensions[2]/2-.04)/.30,0,1))
        desired_rotation=object_rotation@np.column_stack(([0,0,-1],[1,0,0],[0,-1,0]))
        front_rim=settings.get('grasp_layout')=='front_rim'
        rim_contact=settings.get('grasp_layout') in ['front_rim','side_rims']
        initial_left=d.xpos[left_wrist]+d.xmat[left_wrist].reshape(3,3)@left_offset
        targets=[]
        for hand,offset,side in [(wrist,grip_offset,-1),(left_wrist,left_offset,1)]:
            current=d.xpos[hand]+d.xmat[hand].reshape(3,3)@offset
            if front_rim:
                point=objects['position'][f]+object_rotation@np.array([side*.07,dimensions[1]/2,dimensions[2]/2-.009])
                desired_rotation=object_rotation@np.column_stack(([0,0,-1],[0,side,0],[side,0,0]))
            else:
                point=objects['position'][f]+object_rotation@np.array([side*dimensions[0]/2,0,dimensions[2]/2-.009])
                if settings.get('grasp_layout')=='side_rims':desired_rotation=object_rotation@np.column_stack(([0,0,-1],[side,0,0],[0,-side,0]))
            if held_grasp:
                held=held_grasp['right' if hand==wrist else 'left']
                point=objects['position'][f]+object_rotation@np.array(held['wrist_position_in_object'])
                desired_rotation=object_rotation@np.array(held['wrist_rotation_in_object'])
            target=current if settings.get('prepared_bilateral_approach') else current*(1-blend)+point*blend
            current_R=d.xmat[hand].reshape(3,3)
            rotation=current_R if settings.get('prepared_bilateral_approach') else Rotation.from_rotvec(Rotation.from_matrix(desired_rotation@current_R.T).as_rotvec()*blend).as_matrix()@current_R
            targets.append((hand,offset,target,rotation))
        if approach is not None and f<contact_frame:
            targets=[(hand,offset,approach['positions'][f,k],approach['rotations'][f,k]) for k,(hand,offset,_,_) in enumerate(targets)]
        if not held_grasp and contact and previous_frame is not None and contact_frame<=previous_frame<release_start:
            # Once an actual rim grasp exists, guide its wrists with the
            # object, rather than an independently interpolated arm pose.
            # Surface-contact and collision tests still decide feasibility.
            midpoint_data.qpos[:]=q[previous_frame];kin(m,midpoint_data)
            old_R=Rotation.from_quat(objects['quaternion_wxyz'][previous_frame,[1,2,3,0]]).as_matrix()
            transport=object_rotation@old_R.T
            carried=[]
            for hand,offset,_,_ in targets:
                old_hand_R=midpoint_data.xmat[hand].reshape(3,3)
                old_point=midpoint_data.xpos[hand]+old_hand_R@offset
                point=objects['position'][f]+transport@(old_point-objects['position'][previous_frame])
                carried.append((hand,offset,point,transport@old_hand_R))
            targets=carried
        if f>=release_start and previous_frame is not None and previous_frame>=release_start-1:
            # Withdraw from the last fitted grasp rather than jumping directly
            # to an independently reconstructed resting wrist through the rim.
            # Fingers first open, then the hands lift clear, then retract.
            midpoint_data.qpos[:]=q[release_start-1];kin(m,midpoint_data)
            smooth=lambda t:float(np.clip(t,0,1))**2*(3-2*float(np.clip(t,0,1)))
            lift=smooth((release-.2)/.45);retreat=smooth((release-.55)/.45)
            released=[]
            for hand,offset,rest_point,rest_rotation in targets:
                held_rotation=midpoint_data.xmat[hand].reshape(3,3).copy()
                held_point=midpoint_data.xpos[hand]+held_rotation@offset
                clear_point=held_point+np.array([0.,0.,.12])*lift
                point=(1-retreat)*clear_point+retreat*rest_point
                rotation=Rotation.from_rotvec(Rotation.from_matrix(rest_rotation@held_rotation.T).as_rotvec()*retreat).as_matrix()@held_rotation
                released.append((hand,offset,point,rotation))
            targets=released
        target_grip=targets[0][2]
        if previous_frame is not None and not independent:d.qpos[:]=q[previous_frame]
        if previous_frame is not None and settings.get('keypose_seed'):
            # Advance toward the continuous feasible keypose seed before local
            # correction, instead of repeatedly starting from a stalled pose.
            mujoco.mj_differentiatePos(m,difference,1.,q[previous_frame],original[f])
            # The previous 4-degree/12-mm editorial cap saturated many body
            # joints during the source-timed lift. Keep a bounded 180 deg/s
            # body speed (well below the asset's 20+ rad/s hinge limits) and
            # 0.75 m/s root speed; retain the finger cap and collision checks.
            rate=np.full(dim,np.deg2rad(6.));rate[:3]=.025;rate[3:6]=np.deg2rad(3.)
            for k,j in enumerate(joints,6):
                if j in finger_joints:rate[k]=np.deg2rad(6.)
            velocity=np.zeros(m.nv);velocity[active]=np.clip(difference[active],-rate,rate)
            best=None
            # While the crate translates, first transport the preceding grasp
            # with it. Starting with stationary fingers and a moved crate can
            # insert a thin rim through a finger before the local solve starts.
            # This is only a candidate warm start; all body/scene contacts,
            # foot support, temporal limits and final checks still apply.
            delta=objects['position'][f]-objects['position'][previous_frame]
            same_rotation=abs(float(objects['quaternion_wxyz'][f]@objects['quaternion_wxyz'][previous_frame]))>1-1e-10
            if contact and contact_frame<=previous_frame<release_start and same_rotation and np.max(np.abs(delta))<=.025:
                d.qpos[:]=q[previous_frame];d.qpos[:3]+=delta;kin(m,d)
                depth=max([-float(c.dist) for c in stable_contacts(m,d) if robot[c.geom1] or robot[c.geom2]]+[0.])
                best=(depth,d.qpos.copy())
            # Predictor is only a warm start: never leap through the table
            # before the local constrained solve has a chance to act.
            for fraction in [1.,.5,.25,.125,.0625,0.]:
                if best is not None and best[0]<=1e-8:break
                d.qpos[:]=q[previous_frame];mujoco.mj_integratePos(m,d.qpos,velocity,fraction);kin(m,d)
                depth=max([-float(c.dist) for c in stable_contacts(m,d) if robot[c.geom1] or robot[c.geom2]]+[0.])
                if best is None or depth<best[0]:best=(depth,d.qpos.copy())
                if depth<=1e-8:break
            d.qpos[:]=best[1]
        finger_target=[]
        for j in finger_joints:
            index=(j-23) if j<30 else (j-37)
            value=grasp['finger_qpos'][index]*(-1 if j<30 else 1)
            if held_grasp:value=held_grasp['left' if j<30 else 'right']['finger_qpos'][index]
            finger_target.append(original[f,m.jnt_qposadr[j]]*(1-blend)+value*blend)
        # Initialize the actual articulated grasp, not just its wrist center.
        if only_frame is not None and not (source/'repair_source.py').exists():
            for j,target in zip(finger_joints,finger_target):
                d.qpos[m.jnt_qposadr[j]]=np.clip(target,*m.jnt_range[j])
        if held_grasp and contact:
            for j,target in zip(finger_joints,finger_target):d.qpos[m.jnt_qposadr[j]]=target

        resume_contact=False
        if only_frame is not None and (source/'wholebody_repair_audit.json').exists():
            old=json.loads((source/'wholebody_repair_audit.json').read_text())
            resume_contact=any(row['frame']==f and row['max_penetration_m']<=1e-8 and row['foot_error_m']<.005 and max(row['digit_surface_gaps_m'],default=float('inf'))<.005 for row in old['frames'])
        if only_frame is not None and not resume_contact and settings.get('source_task') == 'floor pickup, tabletop placement, release':
            # Put wrists above the rail before attempting fingertip contact.
            # The low-weight wrist guide alone can pull palms/forearms through
            # a crate side while fitting a distant rim. This initial IK is
            # allowed to be infeasible; the following full fit must clear it.
            arm_joints=[j for j in joints if any(part in mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) for part in ['shoulder','elbow','wrist'])]
            addresses=m.jnt_qposadr[arm_joints]
            lower=m.jnt_range[arm_joints,0];upper=m.jnt_range[arm_joints,1]
            seed=np.clip(d.qpos[addresses],lower+1e-8,upper-1e-8)
            def wrist_seed_error(values):
                d.qpos[addresses]=values;kin(m,d);errors=[]
                for hand,offset,target,rotation in targets:
                    errors.extend((d.xpos[hand]+d.xmat[hand].reshape(3,3)@offset-target)*10)
                    errors.extend(Rotation.from_matrix(rotation@d.xmat[hand].reshape(3,3).T).as_rotvec())
                return np.r_[errors,(values-seed)*.01]
            fitted=least_squares(wrist_seed_error,seed,bounds=(lower,upper),max_nfev=120)
            d.qpos[addresses]=fitted.x
            print('WRIST_ABOVE_RIM_SEED',dict(frame=f,cost=float(fitted.cost),evaluations=fitted.nfev),flush=True)

        physical_minimum_clearance=.003
        physical_pair_clearances={}
        def residuals():
            nonlocal physical_minimum_clearance,physical_pair_clearances
            physical_minimum_clearance=.003
            physical_pair_clearances={}
            nonlocal digit_gaps,side_contact_error
            kin(m, d)
            task_j, task_e, cj, ce = [], [], [], []
            for j,target in zip(finger_joints,finger_target):
                if j not in joints:continue
                # The isolated-bar curl is an initialization prior. Once the
                # real rim is engaged, it must not overpower surface contact.
                finger_weight=240. if held_grasp and contact else .3 if contact else 3.
                row=np.zeros(dim);row[np.flatnonzero(active==m.jnt_dofadr[j])[0]]=finger_weight
                task_j.append(row);task_e.append((target-d.qpos[m.jnt_qposadr[j]])*finger_weight)
            digit_gaps=[]
            side_contact_error=0.
            if rim_contact and blend>.8:
                for digit_index,parts in enumerate(digit_parts):
                    contact_rail=contact_rails[digit_index//3]
                    RR=d.geom_xmat[contact_rail].reshape(3,3);center=d.geom_xpos[contact_rail];size=m.geom_size[contact_rail]
                    candidates=[]
                    for g,v in parts:
                        points=v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g];local=(points-center)@RR;nearest=np.clip(local,-size,size);delta=local-nearest;dist=np.linalg.norm(delta,axis=1);idx=int(np.argmin(dist));candidates.append((float(dist[idx]),g,points[idx],delta[idx]))
                    gap,g,point,delta=min(candidates,key=lambda x:x[0]);digit_gaps.append(gap)
                    if settings.get('grasp_layout')=='side_rims' and not held_grasp:
                        # Thumb and fingers must oppose across the narrow rail,
                        # rather than all touching the same face. Use the real
                        # articulated mesh vertices, preserving collision tests.
                        rail_side=-1 if digit_index//3==0 else 1
                        face_side=-rail_side if digit_index%3==0 else rail_side
                        face_candidates=[]
                        for fg,fv in parts:
                            fp=fv@d.geom_xmat[fg].reshape(3,3).T+d.geom_xpos[fg]
                            fl=(fp-center)@RR
                            ft=fl.copy();ft[:,0]=face_side*(size[0]+.0006)
                            ft[:,1]=np.clip(ft[:,1],-.025,.025);ft[:,2]=0.
                            fi=int(np.argmin(np.linalg.norm(ft-fl,axis=1)))
                            face_candidates.append((float(np.linalg.norm(ft[fi]-fl[fi])),fg,fp[fi],RR@(ft[fi]-fl[fi])))
                        _,fg,fp,fe=min(face_candidates,key=lambda x:x[0])
                        mujoco.mj_jac(m,d,j1,None,fp,int(m.geom_bodyid[fg]))
                        task_j.extend(j1[:,active]*120);task_e.extend(fe*120)
                        # Contact near the side-rail midpoint supports the COM;
                        # merely touching its front corner recreates the large
                        # unsupported pitching moment of the front-rim grasp.
                        along=float((point-center)@RR[:,1])
                        side_contact_error=max(side_contact_error,abs(along))
                        if abs(along)>.035:
                            mujoco.mj_jac(m,d,j1,None,point,int(m.geom_bodyid[g]))
                            task_j.append((RR[:,1]@j1[:,active])*120)
                            task_e.append((np.sign(along)*.025-along)*120)
                    if gap>1e-8 and not held_grasp:
                        normal=RR@(delta/gap);mujoco.mj_jac(m,d,j1,None,point,int(m.geom_bodyid[g]));weight=240*((blend-.8)/.2)
                        task_j.append((normal@j1[:,active])*weight);task_e.append((.0006-gap)*weight)
            support_weight=1200 if held_grasp else 400
            point_tasks=[(feet[0],d.xpos[feet[0]],foot_positions[0],support_weight),(feet[1],d.xpos[feet[1]],foot_positions[1],support_weight)]
            # The isolated-bar wrist offset is a guide, not the contact itself.
            # Fit the actual articulated digits to the real rim geometry.
            # Once the actual fingers engage, the inherited wrist guide must
            # yield to their surface constraints. Its accumulated offset is
            # not an independently observed contact target.
            point_tasks += [(hand,d.xpos[hand]+d.xmat[hand].reshape(3,3)@offset,target,12000 if held_grasp and contact else 2 if contact else 30) for hand,offset,target,rotation in targets]
            if not contact:
                point_tasks.append((pelvis,d.xpos[pelvis],original[f,:3],60))
            for body_id,point,target,weight in point_tasks:
                mujoco.mj_jac(m,d,j1,None,point,body_id);task_j.extend(j1[:,active]*weight);task_e.extend((target-point)*weight)
            support_rotation_weight=1200 if held_grasp else 12
            rotation_tasks=[(feet[0],foot_rotations[0],support_rotation_weight),(feet[1],foot_rotations[1],support_rotation_weight)]+[(hand,rotation,6000 if held_grasp and contact else 2 if contact else 8) for hand,offset,target,rotation in targets]
            for body_id,rotation,weight in rotation_tasks:
                mujoco.mj_jac(m,d,None,rotj,d.xpos[body_id],body_id)
                task_j.extend(rotj[:,active]*weight);task_e.extend(Rotation.from_matrix(rotation@d.xmat[body_id].reshape(3,3).T).as_rotvec()*weight)
            if lift_blend>0:
                mujoco.mj_jac(m,d,None,rotj,d.xpos[torso],torso);up=d.xmat[torso].reshape(3,3)[:,2];axis=np.cross(up,[0,0,1]);sine=np.linalg.norm(axis);error=axis/max(sine,1e-9)*np.arctan2(sine,up[2]);weight=30*lift_blend
                task_j.extend((np.diag([1.,1.,0.])@rotj[:,active])*weight);task_e.extend(error*weight)
                row=np.zeros(dim);row[2]=weight;task_j.append(row);task_e.append((original[0,2]-.10-d.qpos[2])*weight)
            for g in ground_geoms:
                if d.geom_xpos[g,2]-m.geom_rbound[g]>=floor_z+.001:continue
                for point in near_ground_points(m,d,g,floor_z+.001):
                    gap_to_ground=point[2]-floor_z
                    mujoco.mj_jac(m,d,j1,None,point,int(m.geom_bodyid[g]))
                    cj.append(j1[2,active].copy());ce.append(.001-gap_to_ground)
            worst = 0.
            samples=[(d,1.)]
            if previous_frame is not None and not independent:
                mujoco.mj_differentiatePos(m,interpolation_velocity,1.,q[previous_frame],d.qpos)
                for fraction in [.25,.5,.75]:
                    midpoint_data.qpos[:]=q[previous_frame]
                    mujoco.mj_integratePos(m,midpoint_data.qpos,interpolation_velocity,fraction)
                    midpoint_data.mocap_pos[0]=(1-fraction)*objects['position'][previous_frame]+fraction*objects['position'][f]
                    a=objects['quaternion_wxyz'][previous_frame];b=objects['quaternion_wxyz'][f];b=b if a@b>=0 else -b
                    midpoint_data.mocap_quat[0]=(1-fraction)*a+fraction*b
                    midpoint_data.mocap_quat[0]/=np.linalg.norm(midpoint_data.mocap_quat[0])
                    kin(m,midpoint_data)
                    # Materialize contact rows now; the midpoint data is reused.
                    for c in stable_contacts(m,midpoint_data):
                        if not(robot[c.geom1] or robot[c.geom2]):continue
                        b1,b2=int(m.geom_bodyid[c.geom1]),int(m.geom_bodyid[c.geom2])
                        is_floor=any((mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or '') in ['collision_floor','v6_floor_slab'] for g in [c.geom1,c.geom2])
                        margin=.0005 if oid in [b1,b2] else .0001 if is_floor else .004
                        if held_grasp and contact and oid in [b1,b2]:margin=0.
                        # Neighboring articulated links can be separated by less
                        # than the scene buffer even in their nominal geometry.
                        # Keep a positive self-clearance without forcing ankle
                        # articulation to compete with flat-foot support.
                        if robot[c.geom1] and robot[c.geom2]:margin=.0001
                        worst=max(worst,-float(c.dist))
                        physical_minimum_clearance=min(physical_minimum_clearance,float(c.dist))
                        pair=tuple(sorted((int(c.geom1),int(c.geom2))));physical_pair_clearances[pair]=min(physical_pair_clearances.get(pair,.003),float(c.dist))
                        if c.dist>=margin:continue
                        mujoco.mj_jac(m,midpoint_data,j1,None,getattr(c,"point1",c.pos),b1);mujoco.mj_jac(m,midpoint_data,j2,None,getattr(c,"point2",c.pos),b2)
                        row=np.array(c.frame[:3])@(j2-j1)[:,active]*fraction
                        if np.linalg.norm(row)>1e-10:cj.append(row);ce.append(margin-c.dist)
            for c in stable_contacts(m,d):
                if not (robot[c.geom1] or robot[c.geom2]):
                    continue
                b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                is_floor=any((mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or '') in ['collision_floor','v6_floor_slab'] for g in [c.geom1,c.geom2])
                margin = .0005+.004*(1-blend) if oid in [b1,b2] else .0001 if is_floor else .005
                if held_grasp and contact and oid in [b1,b2]:margin=0.
                if robot[c.geom1] and robot[c.geom2]:margin=.0001
                worst = max(worst, -float(c.dist))
                physical_minimum_clearance=min(physical_minimum_clearance,float(c.dist))
                pair=tuple(sorted((int(c.geom1),int(c.geom2))));physical_pair_clearances[pair]=min(physical_pair_clearances.get(pair,.003),float(c.dist))
                if c.dist >= margin:
                    continue
                mujoco.mj_jac(m, d, j1, None, getattr(c,"point1",c.pos), b1)
                mujoco.mj_jac(m, d, j2, None, getattr(c,"point2",c.pos), b2)
                row = np.array(c.frame[:3]) @ (j2-j1)[:, active]
                if np.linalg.norm(row) > 1e-10:
                    cj.append(row)
                    ce.append(margin-c.dist)
            return np.array(task_j), np.array(task_e), np.array(cj).reshape(-1, dim), np.array(ce), worst

        if fixed_start and previous_frame is None:d.qpos[:]=q[f]
        iteration=-1
        previous_merit=None;stagnant_steps=0
        for iteration in range(0 if fixed_start and previous_frame is None else 360):
            A, e, C, gap, worst = residuals()
            current_merit=float(e@e+gap@gap*collision_weight)
            if previous_merit is not None:
                stagnant_steps=stagnant_steps+1 if previous_merit-current_merit<=1e-7*max(1.,abs(previous_merit)) else 0
            previous_merit=current_merit
            if iteration>=20 and stagnant_steps>=3:
                print('CONTACT_MERIT_PLATEAU',dict(frame=f,iteration=iteration,merit=current_merit,physical_checks_pending=True),flush=True)
                break
            feasible_hands=all(np.linalg.norm(d.xpos[hand]+d.xmat[hand].reshape(3,3)@offset-target)<.005 for hand,offset,target,rotation in targets)
            if rim_contact and contact:
                feasible_hands=len(digit_gaps)==6 and max(digit_gaps)<.001
                if settings.get('grasp_layout')=='side_rims':feasible_hands=feasible_hands and side_contact_error<=.035
            feasible_feet=np.linalg.norm(d.xpos[feet]-foot_positions,axis=1).max()<.002
            fingers_settled=max(digit_gaps,default=0)<.001 if rim_contact and contact else max(abs(target-d.qpos[m.jnt_qposadr[j]]) for j,target in zip(finger_joints,finger_target))<np.deg2rad(3)
            if held_grasp and contact:
                feasible_hands=all(np.linalg.norm(d.xpos[hand]-target)<held_position_tolerance and np.linalg.norm(Rotation.from_matrix(rotation@d.xmat[hand].reshape(3,3).T).as_rotvec())<held_rotation_tolerance for hand,offset,target,rotation in targets)
                fingers_settled=max(abs(target-d.qpos[m.jnt_qposadr[j]]) for j,target in zip(finger_joints,finger_target))<.001
            settled=iteration>=20 and feasible_hands and feasible_feet and fingers_settled
            if worst <= (1e-8 if held_grasp else .00002) and (np.linalg.norm(e) < .03 or settled):
                break
            mujoco.mj_differentiatePos(m, difference, 1., d.qpos, original[f])
            reg = 2. if not contact else .12
            H = A.T @ A + np.eye(dim)*reg
            rhs = A.T @ e + reg*difference[active]
            lower, upper = np.full(dim, -.04), np.full(dim, .04)
            lower[:3], upper[:3] = -.012, .012
            for k, j in enumerate(joints, 6):
                adr = m.jnt_qposadr[j]
                lower[k] = max(lower[k], m.jnt_range[j, 0]-d.qpos[adr])
                upper[k] = min(upper[k], m.jnt_range[j, 1]-d.qpos[adr])
            if previous_frame is not None and not independent:
                mujoco.mj_differentiatePos(m,difference,1.,d.qpos,q[previous_frame])
                rate=np.full(dim,np.deg2rad(6.));rate[:3]=.025;rate[3:6]=np.deg2rad(3.)
                for k,j in enumerate(joints,6):
                    if j in finger_joints:rate[k]=np.deg2rad(6.)
                lower=np.maximum(lower,difference[active]-rate)
                upper=np.minimum(upper,difference[active]+rate)
                # Bounds express the intersection of joint, workspace and speed limits.
                if np.any(lower>upper):
                    raise RuntimeError(f'Infeasible step bounds at frame {f}: '+str([(int(active[k]),float(lower[k]),float(upper[k])) for k in np.flatnonzero(lower>upper)]))
            result = minimize(lambda x: (.5*x@H@x-rhs@x, H@x-rhs),
                              np.zeros(dim), jac=True, bounds=list(zip(lower, upper)),
                              constraints=[dict(type='ineq', fun=lambda x: C@x-gap, jac=lambda x: C)] if len(gap) else [],
                              method='SLSQP', options=dict(maxiter=50, ftol=1e-8))
            step = result.x
            gradient = -2*(A.T@e+C.T@gap*collision_weight)
            if not result.success or gradient@step >= 0:
                step = lsq_linear(np.vstack([A,C*np.sqrt(collision_weight),np.eye(dim)*np.sqrt(reg)]),np.r_[e,gap*np.sqrt(collision_weight),np.sqrt(reg)*difference[active]],bounds=(lower,upper),method='bvls',max_iter=100).x
            before = d.qpos.copy()
            score = e@e + gap@gap*collision_weight
            accepted = False
            # Candidate optimization may traverse infeasible iterates to
            # escape a poor initialization. This is not an executed trajectory;
            # final geometric/contact checks remain mandatory. Executed
            # frame interpolation is still included in every residual evaluation.
            for fraction in [1., .5, .25, .125, .0625, .03125, .015625, .0078125, .00390625, .001953125]:
                d.qpos[:] = before
                velocity = np.zeros(m.nv)
                velocity[active] = step*fraction
                mujoco.mj_integratePos(m, d.qpos, velocity, 1.)
                _, ne, _, ng, new_worst = residuals()
                if ne@ne + ng@ng*collision_weight < score-1e-10:
                    accepted = True
                    break
            if not accepted:
                # A rank-deficient contact QP can give a poor nonlinear step.
                # Fall back to a projected, diagonally scaled merit gradient.
                gradient=-2*(A.T@e+C.T@gap*collision_weight)
                diagonal=(A*A).sum(0)+(C*C).sum(0)*collision_weight+reg
                steepest=np.clip(-gradient/(2*diagonal),lower,upper)
                for fraction in [1.,.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625,.001953125,.0009765625,.00048828125,.000244140625,.0001220703125,.00006103515625]:
                    d.qpos[:]=before;velocity=np.zeros(m.nv);velocity[active]=steepest*fraction
                    mujoco.mj_integratePos(m,d.qpos,velocity,1.)
                    _,ne,_,ng,new_worst=residuals()
                    if ne@ne+ng@ng*collision_weight<score-1e-10:
                        accepted=True;break
            if not accepted:
                def evaluate_step(step):
                    d.qpos[:]=before;velocity=np.zeros(m.nv);velocity[active]=step
                    mujoco.mj_integratePos(m,d.qpos,velocity,1.)
                    _,ne,_,ng,_=residuals()
                    return float(ne@ne+ng@ng*collision_weight)
                refined,refined_score,refinement=refine_merit(evaluate_step,lower,upper,score)
                accepted=refined_score<score-1e-8
                print('NUMERICAL_MERIT',dict(frame=f,iteration=iteration,accepted=accepted,old_score=float(score),new_score=refined_score,**refinement),flush=True)
                if accepted:continue
            if not accepted:
                d.qpos[:] = before
                if iteration < 350:
                    numerical = []
                    for k in range(dim):
                        values = []
                        for sign in [-1, 1]:
                            d.qpos[:] = before
                            velocity = np.zeros(m.nv);velocity[active[k]] = sign*1e-6
                            mujoco.mj_integratePos(m, d.qpos, velocity, 1.)
                            _, te, _, cg, _ = residuals()
                            values.append(te@te+cg@cg*collision_weight)
                        numerical.append((values[1]-values[0])/2e-6)
                    analytic = -2*(A.T@e+C.T@gap*collision_weight)
                    # Mesh closest features can switch during a contact step.
                    # Use the actual local merit derivative when the analytic
                    # contact linearization fails, without weakening acceptance.
                    numerical=np.asarray(numerical)
                    diagonal=(A*A).sum(0)+(C*C).sum(0)*collision_weight+reg
                    step=np.clip(-numerical/(2*diagonal),lower,upper)
                    for fraction in [1.,.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625,.001953125]:
                        d.qpos[:]=before;velocity=np.zeros(m.nv);velocity[active]=step*fraction
                        mujoco.mj_integratePos(m,d.qpos,velocity,1.)
                        _,ne,_,ng,new_worst=residuals()
                        if ne@ne+ng@ng*collision_weight<score-1e-10:
                            accepted=True;break
                    print('CONTACT_DERIVATIVE_FALLBACK',dict(frame=f,iteration=iteration,accepted=accepted,gradient_error=float(np.max(np.abs(numerical-analytic)))),flush=True)
                    if accepted:continue
                    d.qpos[:] = before
                break
        if held_grasp and contact and not (fixed_start and previous_frame is None):
            _,_,_,_,depth=residuals()
            support=np.linalg.norm(d.xpos[feet]-foot_positions,axis=1).max()
            wrist_drift=any(np.linalg.norm(d.xpos[hand]+d.xmat[hand].reshape(3,3)@offset-target)>held_position_tolerance or np.linalg.norm(Rotation.from_matrix(rotation@d.xmat[hand].reshape(3,3).T).as_rotvec())>held_rotation_tolerance for hand,offset,target,rotation in targets)
            if depth>1e-8 or support>.005 or wrist_drift:
                origin=d.qpos.copy()
                constrained_pairs=sorted(physical_pair_clearances)
                def pair_clearance_target(pair):
                    # A saved supported grasp already defines finger contact.
                    # Requiring a positive air gap contradicts its exact wrist
                    # and finger constraints. Other contacts retain the buffer;
                    # final geometry and gravity checks remain unchanged.
                    bodies=[int(m.geom_bodyid[g]) for g in pair]
                    return -1e-8 if oid in bodies else 1e-5
                def physical_constraints(step):
                    d.qpos[:]=origin;velocity=np.zeros(m.nv);velocity[active]=step
                    mujoco.mj_integratePos(m,d.qpos,velocity,1.)
                    _,_,_,_,penetration=residuals()
                    margins=[physical_minimum_clearance+1e-8,*list(.00499-np.linalg.norm(d.xpos[feet]-foot_positions,axis=1))]
                    for hand,offset,target,rotation in targets:
                        margins.extend([.9*held_position_tolerance-np.linalg.norm(d.xpos[hand]+d.xmat[hand].reshape(3,3)@offset-target),.9*held_rotation_tolerance-np.linalg.norm(Rotation.from_matrix(rotation@d.xmat[hand].reshape(3,3).T).as_rotvec())])
                    # Expose separate active contacts to the optimizer instead
                    # of forcing it to differentiate only a nonsmooth minimum.
                    margins.extend(physical_pair_clearances.get(pair,.003)-pair_clearance_target(pair) for pair in constrained_pairs)
                    return 1000*np.array(margins)
                def physical_pose_is_valid(depth):
                    # Interior targets aid optimization; acceptance uses the
                    # actual support and canonical-wrist limits.
                    return bool(depth<=1e-8 and np.linalg.norm(d.xpos[feet]-foot_positions,axis=1).max()<=.005 and all(
                        np.linalg.norm(d.xpos[hand]+d.xmat[hand].reshape(3,3)@offset-target)<=held_position_tolerance and
                        np.linalg.norm(Rotation.from_matrix(rotation@d.xmat[hand].reshape(3,3).T).as_rotvec())<=held_rotation_tolerance
                        for hand,offset,target,rotation in targets))
                def accepted_step(step):
                    physical_constraints(step);_,_,_,_,depth=residuals()
                    return physical_pose_is_valid(depth)
                fit=minimize_until_feasible(lambda x:(float(x@x),2*x),np.zeros(dim),is_feasible=accepted_step,jac=True,bounds=list(zip(lower,upper)),constraints=[dict(type='ineq',fun=physical_constraints)],method='SLSQP',options=dict(maxiter=120,ftol=1e-12,eps=1e-6))
                margins=physical_constraints(fit.x);_,_,_,_,verified=residuals()
                accepted=physical_pose_is_valid(verified)
                print('CRATE_PHYSICAL_POLISH',dict(frame=f,accepted=accepted,margins=margins.tolist()),flush=True)
                if not accepted and (previous_frame is not None or only_frame is not None):
                    failed_origin=origin.copy()
                    origin=q[previous_frame].copy() if previous_frame is not None else origin.copy()
                    # Use the same frame-to-frame limits as the main solve;
                    # narrower retry bounds can exclude an otherwise valid stance.
                    lo=np.full(dim,-np.deg2rad(6.));hi=-lo;lo[:3]=-.025;hi[:3]=.025;lo[3:6]=-np.deg2rad(3.);hi[3:6]=np.deg2rad(3.)
                    if previous_frame is None:
                        # Isolated-pose diagnostics have no adjacent-frame
                        # velocity restriction. Give them the same Cartesian
                        # feasibility retries as trajectories, with finite root
                        # search bounds and the actual articulated joint limits.
                        lo[:3]=-.15;hi[:3]=.15;lo[3:6]=-.5;hi[3:6]=.5
                        lo[6:]=-np.inf;hi[6:]=np.inf
                    for k,j in enumerate(joints,6):
                        adr=m.jnt_qposadr[j];lo[k]=max(lo[k],m.jnt_range[j,0]-origin[adr]);hi[k]=min(hi[k],m.jnt_range[j,1]-origin[adr])
                    retry=minimize_until_feasible(lambda x:(float(x@x),2*x),np.zeros(dim),is_feasible=accepted_step,jac=True,bounds=list(zip(lo,hi)),constraints=[dict(type='ineq',fun=physical_constraints)],method='SLSQP',options=dict(maxiter=240,ftol=1e-12,eps=1e-6))
                    margins=physical_constraints(retry.x);_,_,_,_,verified=residuals()
                    accepted=physical_pose_is_valid(verified)
                    print('CRATE_PREVIOUS_STANCE_POLISH',dict(frame=f,accepted=accepted,margins=margins.tolist()),flush=True)
                    if not accepted:
                        # Solve Cartesian wrist targets directly before the
                        # nonsmooth norm-violation fallback. This preserves the
                        # same physical targets and final acceptance checks.
                        def wrist_equalities(step):
                            physical_constraints(step);values=[]
                            for hand,offset,target,rotation in targets:
                                values.extend(d.xpos[hand]+d.xmat[hand].reshape(3,3)@offset-target)
                                values.extend(Rotation.from_matrix(rotation@d.xmat[hand].reshape(3,3).T).as_rotvec())
                            return 1000*np.array(values)
                        def environmental_constraints(step):
                            values=physical_constraints(step);return np.r_[values[:3],values[7:]]
                        # A failed norm-constrained solve can be far from the
                        # preceding feasible posture. Preserve its articulation
                        # and transport the root with the object instead; this
                        # starts with exact wrist poses for untranslated rotation.
                        cartesian_seed=np.zeros(dim)
                        if previous_frame is not None and abs(float(objects['quaternion_wxyz'][f]@objects['quaternion_wxyz'][previous_frame]))>1-1e-10:
                            cartesian_seed[:3]=objects['position'][f]-objects['position'][previous_frame]
                        cartesian_seed=np.clip(cartesian_seed,lo,hi)
                        exact=minimize_until_feasible(lambda x:(float(x@x),2*x),cartesian_seed,is_feasible=accepted_step,jac=True,bounds=list(zip(lo,hi)),constraints=[dict(type='eq',fun=wrist_equalities),dict(type='ineq',fun=environmental_constraints)],method='SLSQP',options=dict(maxiter=240,ftol=1e-12,eps=1e-6))
                        margins=physical_constraints(exact.x);_,_,_,_,verified=residuals();accepted=physical_pose_is_valid(verified)
                        print('CRATE_CARTESIAN_RETRY',dict(frame=f,accepted=accepted,iterations=exact.nit,worst_margin=float(margins.min())),flush=True)
                    if not accepted:
                        # First reduce violated constraints directly; minimizing
                        # displacement alone can stall on multiple active limits.
                        # Failed SLSQP steps can be much worse than the preceding
                        # valid pose. Start from the best retained candidate,
                        # measured with this frame's identical constraints.
                        seeds=[np.zeros(dim),cartesian_seed,retry.x,exact.x]
                        seeds=[np.clip(x,lo,hi) for x in seeds]
                        seed_scores=[float(np.minimum(physical_constraints(x),0.)@np.minimum(physical_constraints(x),0.)) for x in seeds]
                        seed=seeds[int(np.argmin(seed_scores))]
                        print('CRATE_FEASIBILITY_SEED',dict(frame=f,squared_violation=seed_scores,selected=int(np.argmin(seed_scores))),flush=True)
                        feasibility=least_squares(lambda x:np.r_[np.minimum(physical_constraints(x),0.),1e-4*x],seed,bounds=(lo,hi),jac='3-point',diff_step=1e-4,max_nfev=600,ftol=1e-12,xtol=1e-12,gtol=1e-12)
                        retry=minimize_until_feasible(lambda x:(float(x@x),2*x),feasibility.x,is_feasible=accepted_step,jac=True,bounds=list(zip(lo,hi)),constraints=[dict(type='ineq',fun=physical_constraints)],method='SLSQP',options=dict(maxiter=120,ftol=1e-12,eps=1e-6))
                        # The displacement-minimizing polish can worsen feasibility.
                        # Retain the better constraint solve instead of discarding it.
                        candidates=[feasibility.x,retry.x]
                        scores=[float(np.minimum(physical_constraints(x),0.).min()) for x in candidates]
                        selected=candidates[int(np.argmax(scores))]
                        print('CRATE_FEASIBILITY_CANDIDATES',dict(frame=f,worst_margins=scores,evaluations=feasibility.nfev),flush=True)
                        retry.x=selected
                        margins=physical_constraints(retry.x);_,_,_,_,verified=residuals()
                        accepted=physical_pose_is_valid(verified)
                        print('CRATE_FEASIBILITY_RETRY',dict(frame=f,accepted=accepted,margins=margins.tolist()),flush=True)
                    if not accepted:origin=failed_origin
                if not accepted:
                    contacts=[]
                    for pair in stable_contacts(m,d):
                        if robot[pair.geom1] or robot[pair.geom2]:contacts.append(dict(distance=float(pair.dist),bodies=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])) for g in [pair.geom1,pair.geom2]]))
                    np.savez(destination/'physical_polish_failed.npz',qpos=d.qpos.copy(),frame=f)
                    write(destination/'physical_polish_failure.json',dict(frame=f,minimum_sampled_clearance_m=physical_minimum_clearance,end_contacts=sorted(contacts,key=lambda x:x['distance'])[:8],margins=margins.tolist()))
                    d.qpos[:]=origin
        q[f] = d.qpos
        _, e, _, gap, worst = residuals()
        row = dict(frame=f, iterations=iteration+1, max_penetration_m=worst,
                   digit_surface_gaps_m=digit_gaps,
                   side_contact_offset_m=side_contact_error if settings.get('grasp_layout')=='side_rims' else None,
                   both_hand_errors_m=[float(np.linalg.norm(d.xpos[hand]+d.xmat[hand].reshape(3,3)@offset-target)) for hand,offset,target,rotation in targets],
                   grip_error_m=float(np.linalg.norm(d.xpos[wrist]+d.xmat[wrist].reshape(3, 3)@grip_offset-target_grip)),
                   foot_error_m=float(np.linalg.norm(d.xpos[feet]-foot_positions, axis=1).max()))
        row['held_gravity_feasible']=gravity_supported(m,d,oid) if held_grasp and contact else None
        row['held_finger_error_rad']=max(abs(target-d.qpos[m.jnt_qposadr[j]]) for j,target in zip(finger_joints,finger_target)) if held_grasp and contact else None
        row['held_wrist_rotation_error_rad']=max(np.linalg.norm(Rotation.from_matrix(rotation@d.xmat[hand].reshape(3,3).T).as_rotvec()) for hand,offset,target,rotation in targets) if held_grasp and contact else None
        # An explicit supported grasp need not put every digit on the same
        # nominated rail. Preserve its wrist/finger articulation and check its
        # actual gravity wrench instead of rejecting an intentionally free digit.
        row['held_grasp_pass']=bool(row['held_gravity_feasible'] and row['held_finger_error_rad']<=.001 and row['held_wrist_rotation_error_rad']<=held_rotation_tolerance and max(row['both_hand_errors_m'])<=held_position_tolerance) if held_grasp and contact else None
        rows_out.append(row)
        write(destination/'repair_rows.json',rows_out)
        contact_error=max(row['both_hand_errors_m']) if held_grasp else max(row['digit_surface_gaps_m'],default=float('inf')) if rim_contact else max(row['both_hand_errors_m'])
        if only_frame is None and contact and (contact_error>.005 or row['foot_error_m']>.005 or (held_grasp and not row['held_grasp_pass'])):
            np.savez(destination/'repair_failed_frame.npz',qpos=q,failed_frame=f)
            write(destination/'repair_failure.json',dict(**row,reason='Lost grasp/support; collision clearance alone is insufficient'))
            raise RuntimeError(f'Candidate lost grasp/support at frame {f}; refusing to propagate invalid contact')
        if only_frame is None and worst>.0001:
            np.savez(destination/'repair_failed_frame.npz',qpos=q,failed_frame=f)
            write(destination/'repair_failure.json',row)
            raise RuntimeError(f'Candidate rejected at frame {f}: penetration {worst:.6f} m; prefix and failed pose preserved')
        if only_frame is not None or f % 20 == 0 or previous_frame is None:
            print(json.dumps(row), flush=True)
            np.savez(destination/'repair_progress.npz',qpos=q,completed_frame=f,fitted_frames=np.array([r['frame'] for r in rows_out]))
        previous_frame = f
    positions = []
    for pose in q:
        d.qpos[:] = pose
        kin(m, d)
        positions.append(d.xpos.copy())
    motion.update(qpos=q, root_translation=q[:, :3], root_quaternion_wxyz=q[:, 3:7],
                  joint_positions=q[:, 7:], body_positions=np.array(positions))
    np.savez(destination/'g1_motion.npz', **motion)
    candidate_valid=all(row['max_penetration_m']<=1e-8 and row['foot_error_m']<=.005 and (row['side_contact_offset_m'] is None or row['side_contact_offset_m']<=.035) and (row['held_grasp_pass'] if row['held_grasp_pass'] is not None else not (contact_frame<=row['frame']<settings.get('release_start',len(q))) or max(row['digit_surface_gaps_m'],default=float('inf'))<=.005) for row in rows_out)
    write(destination/'wholebody_repair_audit.json', dict(frames=rows_out, only_frame=only_frame,frame_range=frame_range,full_sequence=len(rows_out)==len(q),candidate_valid=candidate_valid,
                                                        temporal_limits=dict(body_joint_deg_per_frame=6,hand_joint_deg_per_frame=6,root_axis_m_per_frame=.025,root_rotation_deg_per_frame=3,fps=30),
                                                        physical_grasp_validated=False,held_wrist_position_tolerance_m=held_position_tolerance,held_wrist_rotation_tolerance_rad=held_rotation_tolerance,grasp_height_above_object_center_m=float(dimensions[2]/2-.009),bimanual=True,contact_frame=contact_frame))
    print('CANDIDATE_FIT_VALID' if candidate_valid else 'CANDIDATE_FIT_REJECTED', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source', type=Path)
    p.add_argument('destination', type=Path)
    p.add_argument('--only-frame', type=int)
    p.add_argument('--fixed-start',action='store_true')
    p.add_argument('--frame-range',type=int,nargs=2,metavar=('START','END'),help='Inclusive fitting segment; descending endpoints solve backward from a validated pose')
    a = p.parse_args()
    run(a.source, a.destination, a.only_frame,a.frame_range,a.fixed_start)
