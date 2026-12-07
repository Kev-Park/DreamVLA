"""Bounded whole-body contact repair, retaining foot support and bottle grip.

Every output is a candidate. A separate interpolation audit and visual review
are required; this is kinematic fitting, not a dynamic grasp certificate.
"""
import argparse
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import minimize, lsq_linear
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d

from fit_demo_dreamcontrol_hands import belongs, kin, write
from demo_ground_clearance import lowest_point,ground_height,near_ground_points
from demo_box_separation import stable_contacts
from demo_merit_refinement import refine_merit


def run(source, destination, only_frame=None, frame_range=None, fixed_start=False):
    if fixed_start and frame_range is None:raise ValueError('Fixed start requires a trajectory segment')
    destination.mkdir(parents=True, exist_ok=False)
    for name in ['scene.xml', 'scene_parameters.json', 'retarget_receipt.json',
                 'human_parameters.npz', 'g1_motion.npz', 'object_motion.npz',
                 'hand_model.json', 'manual_path_edits.json']:
        if (source/name).exists():
            shutil.copy2(source/name, destination/name)
    (destination/'environment').symlink_to((source/'environment').resolve(), target_is_directory=True)
    shutil.copy2(source.parent/'shared_scene.json', destination.parent/'shared_scene.json')
    shutil.copy2(__file__, destination/'repair_source.py')
    m = mujoco.MjModel.from_xml_path(str(destination/'scene.xml'))
    m.opt.disableflags = 0
    m.geom_margin[:] = .008
    m.pair_margin[:] = .008
    d = mujoco.MjData(m)
    midpoint_data = mujoco.MjData(m)
    interpolation_velocity = np.zeros(m.nv)
    motion = dict(np.load(source/'g1_motion.npz'))
    objects = dict(np.load(source/'object_motion.npz'))
    q = motion['qpos'].copy()
    q_reference = q.copy()
    clip=int(source.name.removeprefix('clip'))
    settings=json.loads((source/'manual_path_edits.json').read_text())
    human=np.load(source/'human_parameters.npz')
    retarget_meta=json.loads((source/'retarget_receipt.json').read_text())
    observed_joints=human['incam_joints_smpl24']@np.array(retarget_meta['camera_to_robotworld_rotation']).T*retarget_meta['human_to_robot_scale']+retarget_meta['camera_position']
    canonical_grasp=None
    if settings.get('grasp_candidate'):
        grasp_path=Path(settings['grasp_candidate'])
        canonical_grasp=json.loads(grasp_path.read_text())
        canonical_grasp=canonical_grasp.get('best',canonical_grasp)
        shutil.copy2(grasp_path,destination/'grasp_candidate.json')
    collision_weight=1e8 if canonical_grasp else 1e6
    approach_guide = np.load(source/'approach_guide.npz') if (source/'approach_guide.npz').exists() else None
    if approach_guide is not None:
        shutil.copy2(source/'approach_guide.npz', destination/'approach_guide.npz')
    support_path=Path(settings.get('support_reference',str(source.parents[1]/'demo_reconstruction_v12_manual12/clip03')))
    support_reference=np.load(support_path/'g1_motion.npz')['qpos']
    approach_start=settings.get('approach_start',90);contact_frame=settings.get('contact_frame',140)
    original = q.copy()
    if only_frame is None:
        original[:, 7:] = gaussian_filter1d(original[:, 7:], 2., axis=0)
        original[:, :3] = gaussian_filter1d(original[:, :3], 2., axis=0)
    body = lambda name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    feet = [body(s+'_ankle_roll_link') for s in ['left', 'right']]
    wrist = body('right_wrist_yaw_link')
    left_wrist = body('left_wrist_yaw_link')
    pelvis = body('pelvis')
    torso = body('torso_link')
    oid = body('demo_object')
    robot = [belongs(m, int(b), pelvis) for b in m.geom_bodyid]
    joints = [j for j in range(1, m.njnt)
              if 'left_hand_' not in mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)]
    active = np.r_[np.arange(6), [m.jnt_dofadr[j] for j in joints]].astype(int)
    dim = len(active)
    j1 = np.zeros((3, m.nv))
    j2 = j1.copy()
    rotj = j1.copy()
    difference = np.zeros(m.nv)
    direction = np.array([-.8115167, .58432922, 0.])
    grip_rotation = np.column_stack((direction, np.cross([0, 0, 1], direction), [0, 0, 1]))
    grip_offset = np.array([.15, .09, 0.])
    if canonical_grasp:grip_offset=np.array(canonical_grasp['object_center_in_wrist'])
    kin(m,d);floor_z=ground_height(m,d)
    ground_geoms=[g for g in range(m.ngeom) if robot[g] and m.geom_contype[g]]
    # A deeply embedded slab pose has two possible escape directions. Seed above it.
    for f in range(len(original)):
        d.qpos[:]=original[f];kin(m,d)
        bottom=min(lowest_point(m,d,g)[2] for g in ground_geoms)
        if bottom<floor_z:original[f,2]+=floor_z+.001-bottom
    rows_out = []
    frames = [only_frame] if only_frame is not None else range(settings.get("repair_start_frame",0),settings.get('repair_end_frame',len(q)))
    if frame_range is not None:
        if only_frame is not None:raise ValueError('Choose a keypose or a segment')
        start,end=frame_range
        if not 0<=min(start,end)<=max(start,end)<len(q):raise ValueError('Invalid segment')
        frames=range(start,end+(1 if end>=start else -1),1 if end>=start else -1)
        original[start]=q[start]
    previous_frame=None
    for f in frames:
        input_start_pose=q[f].copy()
        d.qpos[:] = support_reference[f]
        d.mocap_pos[0] = objects['position'][f]
        d.mocap_quat[0] = objects['quaternion_wxyz'][f]
        kin(m, d)
        foot_positions = d.xpos[feet].copy()
        # Manual stance correction: place the right foot 10 cm outward
        # so the crouched knee does not occupy the reaching arm's corridor.
        if clip in [3,4]:foot_positions[1, :2] += [.06, .08]
        stance_adjustment=np.asarray(settings.get('stance_adjustment_xy_m',[[0.,0.],[0.,0.]]),dtype=float)
        if stance_adjustment.shape!=(2,2) or not np.isfinite(stance_adjustment).all():raise ValueError('Invalid stance adjustment')
        foot_positions[:,:2]+=stance_adjustment
        foot_rotations = d.xmat[feet].reshape(2, 3, 3).copy()
        source_torso_up=observed_joints[f,12]-observed_joints[f,0];source_torso_up/=np.linalg.norm(source_torso_up)
        source_left=observed_joints[f,1]-observed_joints[f,2];source_left-=source_torso_up*(source_left@source_torso_up);source_left/=np.linalg.norm(source_left)
        source_torso_rotation=np.column_stack([np.cross(source_left,source_torso_up),source_left,source_torso_up])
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
            if bottoms:foot_positions[index,2] -= min(bottoms)-(floor_z+.001)
            if canonical_grasp:
                # Both feet are planted in these bottle clips. Preserve stance
                # and heading, but do not inherit tilted sole rotations from
                # the older retarget (which can force ankle casing overlap).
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
        if clip in [3,4]:
            carry=float(np.clip((objects['position'][f,2]-.28)/.27,0,1))
            relaxed=np.array([-.08*np.cos(yaw)-.18*np.sin(yaw),-.08*np.sin(yaw)+.18*np.cos(yaw),-.22])
            unused_offset=unused_offset*(1-carry)+relaxed*carry
        if canonical_grasp:
            # Observe the idle arm instead of inventing a behind-the-body pose.
            unused_offset=observed_joints[f,20]-observed_joints[f,0]
        initial_grip = d.xpos[wrist] + d.xmat[wrist].reshape(3, 3) @ grip_offset
        initial_rotation = d.xmat[wrist].reshape(3, 3).copy()
        torso_up=d.xmat[torso].reshape(3,3)[:,2].copy()
        lift_blend=float(np.clip((objects['position'][f,2]-.28)/.27,0,1)) if clip in [3,4] else 0.
        torso_up=torso_up*(1-lift_blend)+np.array([0,0,1])*lift_blend
        torso_up/=np.linalg.norm(torso_up)
        contact = f >= contact_frame
        # A canonical grasp's finger configuration is part of the grasp,
        # not a soft posture target that may drift to clear another contact.
        joints = [j for j in range(1,m.njnt)
                  if 'left_hand_' not in mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j)
                  and not (canonical_grasp and contact and 37<=j<44)]
        active=np.r_[np.arange(6),[m.jnt_dofadr[j] for j in joints]].astype(int)
        dim=len(active)
        blend = float(np.clip((f-approach_start)/(contact_frame-approach_start), 0, 1));blend = blend*blend*(3-2*blend)
        target_up = initial_rotation[:, 2]*(1-blend)+np.array([0,0,1])*blend
        target_up /= np.linalg.norm(target_up)
        target_grip = objects['position'][f] + [0, 0, .04] if contact else initial_grip
        target_grip = (1-blend)*target_grip+blend*(objects['position'][f]+[0,0,.04])
        if approach_guide is not None and f < contact_frame:
            target_grip = approach_guide['grip_position'][f]
        target_rotation = grip_rotation if contact else initial_rotation
        if canonical_grasp:
            object_rotation=Rotation.from_quat(objects['quaternion_wxyz'][f,[1,2,3,0]]).as_matrix()
            relative_rotation=Rotation.from_quat(np.array(canonical_grasp['object_quaternion_in_wrist'])[[1,2,3,0]]).as_matrix()
            desired_rotation=object_rotation@relative_rotation.T
            target_rotation=Rotation.from_rotvec(blend*Rotation.from_matrix(desired_rotation@initial_rotation.T).as_rotvec()).as_matrix()@initial_rotation
            target_grip=(1-blend)*initial_grip+blend*objects['position'][f]
            if approach_guide is not None and f < contact_frame:
                # The route is independent of the hand's grasp coordinates.
                # The original guide ended 4 cm above the object center.
                target_grip=approach_guide['grip_position'][f]-np.array([0.,0.,.04])*blend
        if previous_frame is not None:
            d.qpos[:] = q[previous_frame]
        for j in range(37, 44):
            d.qpos[m.jnt_qposadr[j]] = original[f, m.jnt_qposadr[j]]
            if canonical_grasp:
                d.qpos[m.jnt_qposadr[j]]=(1-blend)*original[f,m.jnt_qposadr[j]]+blend*canonical_grasp['finger_qpos'][j-37]
            if contact:
                name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
                value = 0 if 'thumb_0' in name else -.6283185307 if 'thumb_1' in name else -.9424777961 if 'thumb_2' in name else 1.0995574288
                if canonical_grasp:value=canonical_grasp['finger_qpos'][j-37]
                d.qpos[m.jnt_qposadr[j]] = value

        finger_target=d.qpos[[m.jnt_qposadr[j] for j in range(37,44)]].copy()
        if previous_frame is not None and not (canonical_grasp and contact):
            for j in range(37,44):d.qpos[m.jnt_qposadr[j]]=q[previous_frame,m.jnt_qposadr[j]]

        def residuals():
            kin(m, d)
            task_j, task_e, cj, ce = [], [], [], []
            if approach_guide is not None and not canonical_grasp:
                # Rejoin the already validated carry without changing its endpoint.
                join = np.clip((f-contact_frame)/20.,0.,1.)
                if join > 0:
                    mujoco.mj_differentiatePos(m,difference,1.,d.qpos,q_reference[f])
                    task_j.extend(np.eye(dim)*(30*join))
                    task_e.extend(difference[active]*(30*join))
            for j,target in zip(range(37,44),finger_target):
                if m.jnt_dofadr[j] not in active:continue
                finger_weight=2400. if canonical_grasp and contact else 3.
                row=np.zeros(dim);row[np.flatnonzero(active==m.jnt_dofadr[j])[0]]=finger_weight
                task_j.append(row);task_e.append((target-d.qpos[m.jnt_qposadr[j]])*finger_weight)
            mujoco.mj_jac(m,d,j1,None,d.xpos[left_wrist],left_wrist)
            mujoco.mj_jac(m,d,j2,None,d.xpos[pelvis],pelvis)
            idle_weight=40 if canonical_grasp else 12
            task_j.extend((j1-j2)[:,active]*idle_weight)
            task_e.extend((d.xpos[pelvis]+unused_offset-d.xpos[left_wrist])*idle_weight)
            for b, point, target, weight in [
                (feet[0], d.xpos[feet[0]], foot_positions[0], 1200 if canonical_grasp else 80),
                (feet[1], d.xpos[feet[1]], foot_positions[1], 1200 if canonical_grasp else 80),
                (wrist, d.xpos[wrist] + d.xmat[wrist].reshape(3, 3) @ grip_offset, target_grip, 12000 if canonical_grasp else 240)]:
                mujoco.mj_jac(m, d, j1, None, point, b)
                task_j.extend(j1[:, active] * weight)
                task_e.extend((target-point) * weight)
            for b, target, weight in [(feet[0], foot_rotations[0], 120 if canonical_grasp else 12),
                                      (feet[1], foot_rotations[1], 120 if canonical_grasp else 12),
                                      (wrist, target_rotation, 6000 if canonical_grasp else 12)]:
                mujoco.mj_jac(m, d, None, rotj, d.xpos[b], b)
                if b == wrist and not canonical_grasp:
                    axis = np.cross(d.xmat[b].reshape(3, 3)[:, 2], target_up)
                    sine = np.linalg.norm(axis)
                    error = axis/max(sine, 1e-9)*np.arctan2(sine, d.xmat[b].reshape(3, 3)[:, 2]@target_up)
                    projector = np.eye(3)-np.outer(target_up,target_up)
                    task_j.extend(projector@rotj[:, active] * weight)
                    task_e.extend(error * weight)
                else:
                    task_j.extend(rotj[:, active] * weight)
                    task_e.extend(Rotation.from_matrix(target @ d.xmat[b].reshape(3, 3).T).as_rotvec() * weight)
            if canonical_grasp:
                # Preserve observed posture as a soft prior instead of tying
                # torso straightening to the height of the lifted object.
                mujoco.mj_jac(m,d,None,rotj,d.xpos[torso],torso)
                posture_error=Rotation.from_matrix(source_torso_rotation@d.xmat[torso].reshape(3,3).T).as_rotvec()
                task_j.extend(rotj[:,active]*100)
                task_e.extend(posture_error*100)
                mujoco.mj_jac(m,d,j1,None,d.xpos[pelvis],pelvis)
                task_j.extend(j1[:,active]*100)
                task_e.extend((observed_joints[f,0]-d.xpos[pelvis])*100)
            elif clip in [3,4] and lift_blend>0:
                mujoco.mj_jac(m,d,None,rotj,d.xpos[torso],torso)
                current_up=d.xmat[torso].reshape(3,3)[:,2]
                axis=np.cross(current_up,[0,0,1]);sine=np.linalg.norm(axis)
                upright_error=axis/max(sine,1e-9)*np.arctan2(sine,current_up[2])
                task_j.extend((np.diag([1.,1.,0.])@rotj[:,active])*(30*lift_blend))
                task_e.extend(upright_error*(30*lift_blend))
                row=np.zeros(dim);row[2]=30*lift_blend
                task_j.append(row);task_e.append((original[0,2]-.03-d.qpos[2])*30*lift_blend)
            if canonical_grasp and contact:
                point=d.xpos[wrist]+d.xmat[wrist].reshape(3,3)@grip_offset
                mujoco.mj_jac(m,d,j1,None,point,wrist)
                mujoco.mj_jac(m,d,None,rotj,d.xpos[wrist],wrist)
                grasp_j=np.vstack([j1[:,active],rotj[:,active]])
                grasp_e=np.r_[target_grip-point,Rotation.from_matrix(target_rotation@d.xmat[wrist].reshape(3,3).T).as_rotvec()]
                # Keep the full wrist transform within 0.1 mm / 0.1 mrad
                # during collision repair, rather than accepting a detached
                # object because the broad kinematic gate is five millimeters.
                for row,error in zip(grasp_j,grasp_e):
                    for sign in [-1.,1.]:
                        if sign*error>1e-4:
                            cj.append(sign*row);ce.append(sign*error-1e-4)
            for g in ground_geoms:
                if d.geom_xpos[g,2]-m.geom_rbound[g]>=floor_z+.001:continue
                for point in near_ground_points(m,d,g,floor_z+.001):
                    gap_to_ground=point[2]-floor_z
                    mujoco.mj_jac(m,d,j1,None,point,int(m.geom_bodyid[g]))
                    cj.append(j1[2,active].copy());ce.append(.001-gap_to_ground)
            worst = 0.
            samples=[(d,1.)]
            if previous_frame is not None:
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
                        margin=.0001 if oid in [b1,b2] else .001
                        if canonical_grasp:margin=.0001
                        if robot[c.geom1] and robot[c.geom2]:margin=.0001
                        worst=max(worst,-float(c.dist))
                        if c.dist>=margin:continue
                        mujoco.mj_jac(m,midpoint_data,j1,None,getattr(c,"point1",c.pos),b1);mujoco.mj_jac(m,midpoint_data,j2,None,getattr(c,"point2",c.pos),b2)
                        row=np.array(c.frame[:3])@(j2-j1)[:,active]*fraction
                        if np.linalg.norm(row)>1e-10:cj.append(row);ce.append(margin-c.dist)
            for c in stable_contacts(m,d):
                if not (robot[c.geom1] or robot[c.geom2]):
                    continue
                b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                margin = .0005+.004*(1-blend) if oid in [b1,b2] else .00005 if any(m.geom_type[g]==mujoco.mjtGeom.mjGEOM_PLANE for g in [c.geom1,c.geom2]) else .002
                if canonical_grasp and contact and oid in [b1,b2]:margin=.0001
                # In a tight supported grasp, the former 2 mm scene buffer can
                # push the wrist off an otherwise separated finger enclosure.
                # Use a positive 0.1 mm buffer; final zero-penetration and dense
                # interpolation checks remain unchanged.
                if canonical_grasp:margin=min(margin,.0001)
                if robot[c.geom1] and robot[c.geom2]:margin=.0001
                worst = max(worst, -float(c.dist))
                if c.dist >= margin:
                    continue
                mujoco.mj_jac(m, d, j1, None, getattr(c,"point1",c.pos), b1)
                mujoco.mj_jac(m, d, j2, None, getattr(c,"point2",c.pos), b2)
                row = np.array(c.frame[:3]) @ (j2-j1)[:, active]
                if np.linalg.norm(row) > 1e-10:
                    cj.append(row)
                    ce.append(margin-c.dist)
            return np.array(task_j), np.array(task_e), np.array(cj).reshape(-1, dim), np.array(ce), worst

        iteration=-1
        for iteration in range(0 if fixed_start and previous_frame is None else 360 if canonical_grasp else 180):
            A, e, C, gap, worst = residuals()
            feasible_grip=np.linalg.norm(d.xpos[wrist]+d.xmat[wrist].reshape(3,3)@grip_offset-target_grip)<.0015
            feasible_feet=np.linalg.norm(d.xpos[feet]-foot_positions,axis=1).max()<.001
            upright_error=np.linalg.norm(d.xmat[torso].reshape(3,3)[:2,2]) if clip in [3,4] and lift_blend>.9 else 0.
            height_error=abs(d.qpos[2]-(original[0,2]-.03)) if clip in [3,4] and lift_blend>.9 else 0.
            if canonical_grasp:
                upright_error=np.linalg.norm(np.cross(d.xmat[torso].reshape(3,3)[:,2],source_torso_up))
                height_error=abs(d.qpos[2]-observed_joints[f,0,2])
            settled=iteration>=20 and feasible_grip and feasible_feet and upright_error<.08 and height_error<.10
            if canonical_grasp:
                settled=settled and np.linalg.norm(Rotation.from_matrix(target_rotation@d.xmat[wrist].reshape(3,3).T).as_rotvec())<.001 and np.max(np.abs(d.qpos[[m.jnt_qposadr[j] for j in range(37,44)]]-finger_target))<.001
            if worst <= (1e-8 if canonical_grasp else .00002) and (np.linalg.norm(e) < .03 or settled):
                break
            mujoco.mj_differentiatePos(m, difference, 1., d.qpos, original[f])
            reg = .12
            H = A.T @ A + np.eye(dim)*reg
            rhs = A.T @ e + reg*difference[active]
            lower, upper = np.full(dim, -.04), np.full(dim, .04)
            lower[:3], upper[:3] = -.012, .012
            for k, j in enumerate(joints, 6):
                adr = m.jnt_qposadr[j]
                lower[k] = max(lower[k], m.jnt_range[j, 0]-d.qpos[adr])
                upper[k] = min(upper[k], m.jnt_range[j, 1]-d.qpos[adr])
            if previous_frame is not None:
                mujoco.mj_differentiatePos(m,difference,1.,d.qpos,q[previous_frame])
                rate=np.full(dim,np.deg2rad(4.));rate[:3]=.012;rate[3:6]=np.deg2rad(2.)
                for k,j in enumerate(joints,6):
                    if j>=37:rate[k]=np.deg2rad(6.)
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
            for fraction in [1., .5, .25, .125, .0625, .03125, .015625, .0078125, .00390625, .001953125]:
                d.qpos[:] = before
                velocity = np.zeros(m.nv)
                velocity[active] = step*fraction
                mujoco.mj_integratePos(m, d.qpos, velocity, 1.)
                _, ne, _, ng, _ = residuals()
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
                    _,ne,_,ng,_=residuals()
                    if ne@ne+ng@ng*collision_weight<score-1e-10:
                        accepted=True;break
            if not accepted:
                d.qpos[:]=before
                _,_,_,_,current_penetration=residuals()
                exact_grip=np.linalg.norm(d.xpos[wrist]+d.xmat[wrist].reshape(3,3)@grip_offset-target_grip)
                exact_rotation=np.linalg.norm(Rotation.from_matrix(target_rotation@d.xmat[wrist].reshape(3,3).T).as_rotvec())
                support_error=np.linalg.norm(d.xpos[feet]-foot_positions,axis=1).max()
                if canonical_grasp and current_penetration<=1e-8 and exact_grip<1e-4 and exact_rotation<1e-4 and support_error<.002:
                    # A feasible pose at a stalled analytic step need not spend
                    # thousands of numerical evaluations chasing a tiny soft
                    # human-posture improvement. Keep the stricter physical
                    # tolerances here; final/interpolated audits are unchanged.
                    print('FEASIBLE_LOCAL_CONVERGENCE',f,iteration,flush=True)
                    break
                def evaluate_step(step):
                    d.qpos[:]=before;velocity=np.zeros(m.nv);velocity[active]=step
                    mujoco.mj_integratePos(m,d.qpos,velocity,1.)
                    _,ne,_,ng,_=residuals()
                    return float(ne@ne+ng@ng*collision_weight)
                refined,refined_score,refinement=refine_merit(evaluate_step,lower,upper,score)
                accepted=refined_score<score-1e-8
                print('NUMERICAL_MERIT',dict(frame=f,iteration=iteration,accepted=accepted,old_score=float(score),new_score=refined_score,**refinement),flush=True)
                if accepted and canonical_grasp and score-refined_score<1e-7*max(1.,score):
                    _,_,_,_,remaining_depth=residuals()
                    if remaining_depth<1e-3:
                        print('POSTURE_STALLED_ENTER_PHYSICAL_POLISH',f,flush=True)
                        break
                if accepted:continue
            if not accepted:
                d.qpos[:] = before
                if only_frame is not None:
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
                    print('STALLED',dict(success=bool(result.success),message=str(result.message),score=float(score),gradient_error=float(np.max(np.abs(np.array(numerical)-analytic))),numeric=numerical,analytic=analytic.tolist()),flush=True)
                    d.qpos[:] = before
                break
        # Soft observed-posture costs can retain micron-scale penetration at
        # their minimum. Restore physical feasibility with the smallest bounded
        # displacement, keeping the existing grasp, support and speed gates.
        # This does not relax the final collision tolerance.
        if canonical_grasp and not (fixed_start and previous_frame is None):
            _, _, _, _, polish_depth = residuals()
            if 1e-8 < polish_depth < 1e-3:
                polish_origin = d.qpos.copy()
                def polish_constraints(step):
                    d.qpos[:] = polish_origin
                    velocity = np.zeros(m.nv); velocity[active] = step
                    mujoco.mj_integratePos(m,d.qpos,velocity,1.)
                    _, _, _, _, depth = residuals()
                    grip = np.linalg.norm(d.xpos[wrist]+d.xmat[wrist].reshape(3,3)@grip_offset-target_grip)
                    rotation = np.linalg.norm(Rotation.from_matrix(target_rotation@d.xmat[wrist].reshape(3,3).T).as_rotvec())
                    support = np.linalg.norm(d.xpos[feet]-foot_positions,axis=1).max()
                    ankle_distances=[]
                    for contact_pair in stable_contacts(m,d):
                        names=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])) or '' for g in [contact_pair.geom1,contact_pair.geom2]]
                        if all('_ankle_' in name for name in names):ankle_distances.append(float(contact_pair.dist))
                    ankle_clearance=min(ankle_distances,default=.003)
                    # Aim inside the physical limits so SLSQP's small
                    # inequality residual does not land just outside them.
                    return 1000*np.array([1e-10-depth,9e-5-grip,9e-5-rotation,.00499-support,ankle_clearance-1e-5])
                polish = minimize(lambda x: (float(x@x),2*x),np.zeros(dim),jac=True,
                    bounds=list(zip(lower,upper)),constraints=[dict(type='ineq',fun=polish_constraints)],
                    method='SLSQP',options=dict(maxiter=60,ftol=1e-12))
                margins = polish_constraints(polish.x)
                _, _, _, _, verified_depth = residuals()
                accepted_polish = bool(verified_depth<=1e-8 and np.all(margins[1:]>=-.001))
                print('PHYSICAL_POLISH',dict(frame=f,accepted=accepted_polish,success=bool(polish.success),margins=margins.tolist()),flush=True)
                if not accepted_polish and contact and previous_frame is not None:
                    failed_origin=polish_origin.copy()
                    # A posture-driven iterate can enter a different contact
                    # basin. Retry feasibility from the last validated stance,
                    # while still targeting this frame's object and support.
                    polish_origin=q[previous_frame].copy()
                    lo=np.full(dim,-np.deg2rad(4.));hi=-lo;lo[:3]=-.012;hi[:3]=.012;lo[3:6]=-np.deg2rad(2.);hi[3:6]=np.deg2rad(2.)
                    for k,j in enumerate(joints,6):
                        adr=m.jnt_qposadr[j];lo[k]=max(lo[k],m.jnt_range[j,0]-polish_origin[adr]);hi[k]=min(hi[k],m.jnt_range[j,1]-polish_origin[adr])
                    retry=minimize(lambda x:(float(x@x),2*x),np.zeros(dim),jac=True,bounds=list(zip(lo,hi)),constraints=[dict(type='ineq',fun=polish_constraints)],method='SLSQP',options=dict(maxiter=240,ftol=1e-12))
                    margins=polish_constraints(retry.x);_,_,_,_,verified_depth=residuals()
                    accepted_polish=bool(verified_depth<=1e-8 and np.all(margins[1:]>=-.001))
                    print('PREVIOUS_STANCE_POLISH',dict(frame=f,accepted=accepted_polish,margins=margins.tolist()),flush=True)
                    if not accepted_polish:polish_origin=failed_origin
                if not accepted_polish:d.qpos[:]=polish_origin
        if fixed_start and previous_frame is None and not np.allclose(d.qpos,input_start_pose,atol=1e-12,rtol=0):
            raise RuntimeError('Fixed boundary pose changed during initialization')
        q[f] = d.qpos
        _, e, _, gap, worst = residuals()
        row = dict(frame=f, iterations=iteration+1, max_penetration_m=worst,
                   wrist_rotation_error_rad=float(np.linalg.norm(Rotation.from_matrix(target_rotation@d.xmat[wrist].reshape(3,3).T).as_rotvec())),
                   pelvis_height_m=float(d.qpos[2]),torso_upright_cosine=float(d.xmat[torso].reshape(3,3)[2,2]),
                   grip_error_m=float(np.linalg.norm(d.xpos[wrist]+d.xmat[wrist].reshape(3, 3)@grip_offset-target_grip)),
                   foot_error_m=float(np.linalg.norm(d.xpos[feet]-foot_positions, axis=1).max()))
        rows_out.append(row)
        write(destination/'repair_rows.json',rows_out)
        if only_frame is None and (worst>1e-8 or row['foot_error_m']>.005 or (contact and (row['grip_error_m']>.005 or row['wrist_rotation_error_rad']>.01))):
            np.savez(destination/'repair_failed_frame.npz',qpos=q,failed_frame=f)
            write(destination/'repair_failure.json',row)
            raise RuntimeError(f'Invalid bottle pose at frame {f}; preserved output and stopped propagation')
        if only_frame is not None or f % 20 == 0:
            print(json.dumps(row), flush=True)
        np.savez(destination/'repair_progress.npz',qpos=q,completed_frame=f,fitted_frames=np.array([r['frame'] for r in rows_out]))
        previous_frame=f
    positions = []
    for pose in q:
        d.qpos[:] = pose
        kin(m, d)
        positions.append(d.xpos.copy())
    motion.update(qpos=q, root_translation=q[:, :3], root_quaternion_wxyz=q[:, 3:7],
                  joint_positions=q[:, 7:], body_positions=np.array(positions))
    np.savez(destination/'g1_motion.npz', **motion)
    geometry_valid=all(row['max_penetration_m']<=1e-8 for row in rows_out)
    support_valid=all(row['foot_error_m']<=.005 for row in rows_out)
    grasp_valid=all(row['grip_error_m']<=.005 and row['wrist_rotation_error_rad']<=.01 for row in rows_out if row['frame']>=contact_frame)
    write(destination/'wholebody_repair_audit.json', dict(frames=rows_out, only_frame=only_frame,
                                                        fixed_start=fixed_start,frame_range=frame_range,
                                                        candidate_valid=geometry_valid and support_valid and grasp_valid,
                                                        full_sequence=len(rows_out)==len(q),interpolation_validated=False,
                                                        physical_grasp_validated=False,grasp_height_above_object_center_m=0. if canonical_grasp else .04,contact_frame=contact_frame))
    print('CANDIDATE_FIT_VALID' if geometry_valid and support_valid and grasp_valid else 'CANDIDATE_FIT_REJECTED', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source', type=Path)
    p.add_argument('destination', type=Path)
    p.add_argument('--only-frame', type=int)
    p.add_argument('--frame-range',type=int,nargs=2)
    p.add_argument('--fixed-start',action='store_true')
    a = p.parse_args()
    run(a.source, a.destination, a.only_frame,a.frame_range,a.fixed_start)
