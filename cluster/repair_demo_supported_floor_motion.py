# Separate floor-bottle candidate; concurrent fit implementations remain unchanged.
"""Fit a continuously speed-bounded waist/arm trajectory with cubic splines.

All upper-body joints including DreamControl fingers are editable.
Uniform objectives across time; no task-phase labels. Earlier retargeted torso
orientation is a posture prior, not ground-truth human orientation. Independent
full-video, collision, room and continuity evidence is required for promotion.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import minimize, LinearConstraint
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation
from demo_box_separation import stable_contacts
from fit_demo_dreamcontrol_hands import kin, belongs
from demo_fit_room_proxies import build as build_room
from demo_source_landmark_objective import SourceLandmarks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'reference', 'destination', 'alignment', 'room_glb', 'registration', 'support_audit', 'grasp', 'tracking', 'support_coordinates'):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    paths = [a.source/n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    paths += [a.reference/n for n in ('scene.xml', 'g1_motion.npz')]
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    m = mujoco.MjModel.from_xml_path(str(paths[0])); d = mujoco.MjData(m)
    m.opt.disableflags = 0; m.opt.ccd_tolerance = 1e-10; m.opt.ccd_iterations = 200
    m.geom_margin[:] = np.maximum(m.geom_margin, .001)
    m.pair_margin[:] = np.maximum(m.pair_margin, .001)
    rm = mujoco.MjModel.from_xml_path(str(paths[3])); rd = mujoco.MjData(rm)
    values = dict(np.load(paths[1])); original = values['qpos']
    reference = np.load(paths[4])['qpos']; objects = dict(np.load(paths[2]))
    assert len(original) == len(reference)
    mutable_names = [m.geom(g).name for g in range(m.ngeom) if belongs(m,int(m.geom_bodyid[g]),m.body('pelvis').id) and (m.geom_contype[g] or m.geom_conaffinity[g])]
    m, room = build_room(paths[0],a.room_glb,a.registration,original,mutable_names,native_contacts=True)
    d = mujoco.MjData(m)
    m.opt.disableflags=0; m.opt.ccd_tolerance=1e-10; m.opt.ccd_iterations=200
    m.geom_margin[:] = np.maximum(m.geom_margin,.002); m.pair_margin[:] = np.maximum(m.pair_margin,.002)
    support_report=json.loads((a.support_audit/'room_hull_audit.json').read_text())
    for input_path in paths[:3]:
        if support_report['input_sha256'][str(input_path.resolve())] != hashes[str(input_path.resolve())]:
            raise ValueError('Foot support evidence does not match original parent')
    support_rows=json.loads((a.support_audit/'foot_support_samples.json').read_text())
    initial_support=next(row for row in support_rows if row['frame']==0 and row['fraction']==0)
    registration=json.loads(a.registration.read_text())
    up=np.asarray(registration['rigid_transform']['rotation']).T@np.array([0.,0.,1.])
    coordinates=json.loads(a.support_coordinates.read_text())
    for path in paths[:3]:
        assert coordinates['input_sha256'][str(path.resolve())]==hashes[str(path.resolve())]
    hashes[str(a.support_coordinates.resolve())]=hashlib.sha256(a.support_coordinates.read_bytes()).hexdigest()
    object_rows=[row for row in coordinates['rows'] if row['frame']==0 and row['body']=='demo_object']
    gaps=[gap['vertical_gap_m'] for row in object_rows for gap in row['surface_gaps'].values() if gap['footprint_inside_surface_aabb']]
    if not gaps:raise ValueError('No supported initial object footprint')
    object_lift=.0001-min(gaps)
    if not 0<object_lift<.06:raise ValueError('Unexpected object support correction')
    object_delta=up*object_lift
    objects['position']=objects['position']+object_delta
    feet=[m.body(side+'_ankle_roll_link').id for side in ('left','right')]
    d.qpos[:]=original[0]; kin(m,d)
    foot_positions=d.xpos[feet].copy(); foot_rotations=d.xmat[feet].reshape(2,3,3).copy()
    support_shifts=[]
    for index,side in enumerate(('left','right')):
        shift=.0001-float(initial_support[side+'_minimum_gap_m'])
        if abs(shift)>.06: raise ValueError('Foot support adjustment exceeds independently diagnosed 6 cm bound')
        foot_positions[index]+=up*shift; support_shifts.append(shift)
    for extra in [a.room_glb,a.registration,a.support_audit/'room_hull_audit.json',a.support_audit/'foot_support_samples.json',Path(__file__).with_name('demo_fit_room_proxies.py')]:
        hashes[str(extra.resolve())]=hashlib.sha256(extra.read_bytes()).hexdigest()
    prefixes = ('waist_', 'right_shoulder_', 'right_elbow_', 'right_wrist_',
                'left_shoulder_', 'left_elbow_', 'left_wrist_', 'left_hand_', 'right_hand_', 'left_hip_', 'left_knee_', 'left_ankle_', 'right_hip_', 'right_knee_', 'right_ankle_')
    joints = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.joint(j).name.startswith(prefixes)]
    assert len(joints) == 43
    adr = m.jnt_qposadr[joints]; dofs = m.jnt_dofadr[joints]
    baseline = original[:, adr].copy(); n, width = baseline.shape
    # Historical clip3 inputs use symlink aliases; preserve the original report
    # and normalize only its provenance keys for the resolved-path validator.
    original_alignment=a.alignment
    alignment_report=json.loads(original_alignment.read_text())
    resolved_hashes={}
    for path,digest in alignment_report['input_sha256'].items():
        resolved=str(Path(path).resolve())
        if resolved in resolved_hashes and resolved_hashes[resolved]!=digest:
            raise ValueError('Conflicting aliased alignment input hashes')
        resolved_hashes[resolved]=digest
    alignment_report['input_sha256']=resolved_hashes
    normalized=original_alignment.with_name(original_alignment.stem+'_resolved.json')
    normalized.parent.mkdir(parents=True,exist_ok=True)
    if normalized.exists():raise ValueError('Resolved alignment output already exists')
    normalized.write_text(json.dumps(alignment_report,indent=2))
    hashes[str(original_alignment.resolve())]=hashlib.sha256(original_alignment.read_bytes()).hexdigest()
    a.alignment=normalized
    landmarks = SourceLandmarks(m, a.alignment, a.source, n)
    mapping=list(json.loads(a.alignment.read_text())['mapping'].values())
    landmarks.indices=list(range(len(mapping)));landmarks.bodies=[m.body(name).id for name in mapping];landmarks.weight=2.
    hashes.update(landmarks.input_sha256)
    idle_columns = [i for i,j in enumerate(joints) if m.joint(j).name.startswith(('left_shoulder_', 'left_elbow_', 'left_wrist_'))]
    idle_reference_addresses = [int(rm.jnt_qposadr[rm.joint(m.joint(joints[i]).name).id]) for i in idle_columns]
    idle_reference = reference[:, idle_reference_addresses]
    assert len(idle_columns) == 7
    finger_columns = [i for i,j in enumerate(joints) if '_hand_' in m.joint(j).name]
    assert len(finger_columns) == 14
    grasp_report=json.loads((a.grasp/'pose_polish.json').read_text())
    assert grasp_report['single_pose_checks_pass'] and not grasp_report['accepted_trajectory']
    grip=np.load(a.grasp/'polished_pose.npz'); grip_frame=int(grip['source_frame'])
    independent=json.loads((a.grasp/'independent_grasp/manifold_grasp.json').read_text())
    assert independent['gravity_feasible']
    for file in paths[:3]:
        assert grasp_report['input_sha256'][str(file.resolve())]==hashes[str(file.resolve())]
    # Preserve isolated-pose evidence; this is a sibling candidate of the original
    # motion, not a promotion of the pending registered-motion trajectory.
    for file in [a.grasp/'pose_polish.json',a.grasp/'polished_pose.npz',a.grasp/'independent_grasp/manifold_grasp.json',a.tracking]:
        hashes[str(file.resolve())]=hashlib.sha256(file.read_bytes()).hexdigest()
    right_fingers=[i for i,j in enumerate(joints) if m.joint(j).name.startswith('right_hand_')]
    observation=json.loads(a.tracking.read_text()); boxes=np.asarray(observation['boxes_xywh'])
    alignment_report=json.loads(a.alignment.read_text())
    wrist_index=list(alignment_report['mapping'].values()).index('right_wrist_yaw_link')
    observed=landmarks.detector[:,wrist_index]
    assert boxes.shape==(n,4)
    if np.mean(observed[:,2]>=.5)<.8:raise ValueError('Insufficient confident wrist observations')
    gap=np.linalg.norm(np.maximum(np.maximum(boxes[:,:2]-observed[:,:2],observed[:,:2]-boxes[:,:2]-boxes[:,2:]),0),axis=1)
    # A soft, observation-driven contact cue, calibrated to the checked pose.
    # No frame ranges or reach/grasp/carry labels enter the objective.
    proximity=np.exp(-.5*(np.maximum(gap-gap[grip_frame],0)/20.)**2)
    height=(objects['position']-objects['position'][0])@up
    airborne=np.clip(height/.01,0,1);airborne=airborne**2*(3-2*airborne)
    contact=np.maximum(proximity*np.clip(observed[:,2],0,1),airborne)
    finger_targets=baseline.copy()
    finger_targets[:,right_fingers]=(1-contact[:,None])*baseline[:,right_fingers]+contact[:,None]*grip['qpos'][adr[right_fingers]]
    torso = m.body('torso_link').id; rt = rm.body('torso_link').id
    wrists = [m.body(s+'_wrist_yaw_link').id for s in ('left', 'right')]
    mc = int(m.body_mocapid[m.body('demo_object').id]); assert mc >= 0
    targets = []
    yaw = lambda r: np.arctan2(r[1, 0], r[0, 0])
    for frame in range(n):
        d.qpos[:] = original[frame]; kin(m, d)
        rd.qpos[:] = reference[frame]; mujoco.mj_kinematics(rm, rd)
        current = d.xmat[torso].reshape(3, 3); previous = rd.xmat[rt].reshape(3, 3)
        target = Rotation.from_euler('z', yaw(current)-yaw(previous)).as_matrix()@previous
        targets.append((target, d.xpos[wrists].copy(), d.xmat[wrists].reshape(2, 3, 3).copy()))
    relative=grasp_report['object_relative_wrist']
    grip_world=[];grip_rotations=[]
    for frame in range(n):
        rotation=Rotation.from_quat(objects['quaternion_wxyz'][frame][[1,2,3,0]]).as_matrix()
        grip_world.append(objects['position'][frame]+rotation@np.asarray(relative['position']))
        grip_rotations.append(rotation@np.asarray(relative['rotation']))
    grip_world=np.asarray(grip_world)
    camera_grip=landmarks.rotation@grip_world[grip_frame]+landmarks.offset
    pixel=landmarks.K@camera_grip;pixel=pixel[:2]/pixel[2]
    pixel_offset=pixel-observed[grip_frame,:2]
    for frame,(torso_target,positions,rotations) in enumerate(targets):
        # Follow observed approach in the fixed source camera, using the prior
        # wrist depth; blend to the checked object-relative grasp near contact.
        prior_camera=landmarks.rotation@positions[1]+landmarks.offset
        ray=np.linalg.solve(landmarks.K,np.r_[observed[frame,:2]+pixel_offset,1.])
        approach=landmarks.rotation.T@(ray*(prior_camera[2]/ray[2])-landmarks.offset)
        positions[1]=(1-contact[frame])*approach+contact[frame]*grip_world[frame]
        from scipy.spatial.transform import Slerp
        rotations[1]=Slerp([0,1],Rotation.from_matrix([rotations[1],grip_rotations[frame]]))([contact[frame]]).as_matrix()[0]
    a.destination.mkdir(parents=True, exist_ok=False)
    (a.destination/'contact_targets.json').write_text(json.dumps(dict(source_wrist_bbox_gap_px=gap.tolist(),contact_weight=contact.tolist(),object_height_delta_m=height.tolist(),grasp_frame=grip_frame,working_wrist_targets=[t[1][1].tolist() for t in targets],limitations=['Monocular depth and wrist-to-palm offset remain inferred.','Airborne cue assumes the object begins on the independently checked floor support.','Static grasp evidence is not a dynamics certificate.']),indent=2))
    image_checks = landmarks.validate_gradient(m,d,original,adr,dofs)
    (a.destination/'image_gradient_check.json').write_text(json.dumps(image_checks,indent=2))
    jp = np.zeros((3, m.nv)); jr = jp.copy(); j2 = jp.copy()
    calls = 0; started = time.time()
    def objective(flat):
        nonlocal calls
        x = flat.reshape(n, width); delta = x-baseline
        cost = .1*float(np.sum(delta**2)); grad = .2*delta
        finger_error = x[:, finger_columns]-finger_targets[:,finger_columns]
        cost += 1e4*float(np.sum(finger_error**2)); grad[:, finger_columns] += 2e4*finger_error
        idle_error = x[:, idle_columns]-idle_reference
        cost += 100.*float(np.sum(idle_error**2)); grad[:, idle_columns] += 200.*idle_error
        for order, weight in ((1, 20.), (2, 200.)):
            diff = np.diff(x, n=order, axis=0); cost += weight*float(np.sum(diff**2))
            g = 2*weight*diff
            if order == 1:
                grad[:-1] -= g; grad[1:] += g
            else:
                grad[:-2] += g; grad[1:-1] -= 2*g; grad[2:] += g
        worst = 0.
        for frame, (target, positions, rotations) in enumerate(targets):
            d.qpos[:] = original[frame]; d.qpos[adr] = x[frame]
            d.mocap_pos[mc] = objects['position'][frame]; d.mocap_quat[mc] = objects['quaternion_wxyz'][frame]
            kin(m, d)
            image_cost, image_gradient = landmarks.evaluate(m,d,frame,dofs)
            cost += image_cost; grad[frame] += image_gradient
            for body, rotation, weight in [(torso, target, 250.), (wrists[1], rotations[1], 3000.+1e5*contact[frame]), (wrists[0], rotations[0], .1)]:
                error = Rotation.from_matrix(d.xmat[body].reshape(3, 3)@rotation.T).as_rotvec()
                mujoco.mj_jacBody(m, d, jp, jr, body)
                cost += weight*float(error@error); grad[frame] += 2*weight*(error@jr[:, dofs])
            for i, weight in ((0, 10.), (1, 1e5+1e7*contact[frame])):
                error = d.xpos[wrists[i]]-positions[i]
                mujoco.mj_jacBody(m, d, jp, jr, wrists[i])
                cost += weight*float(error@error); grad[frame] += 2*weight*(error@jp[:, dofs])
            for index, foot in enumerate(feet):
                error=d.xpos[foot]-foot_positions[index]
                rotation=Rotation.from_matrix(d.xmat[foot].reshape(3,3)@foot_rotations[index].T).as_rotvec()
                mujoco.mj_jacBody(m,d,jp,jr,foot)
                cost+=1e6*float(error@error)+1e4*float(rotation@rotation)
                grad[frame]+=2e6*(error@jp[:,dofs])+2e4*(rotation@jr[:,dofs])
            pairs = {}
            for c in stable_contacts(m, d):
                key = tuple(sorted((int(c.geom1), int(c.geom2))))
                if key not in pairs or c.dist < pairs[key].dist: pairs[key] = c
            for c in pairs.values():
                is_hand_object=(m.body('demo_object').id in m.geom_bodyid[[c.geom1,c.geom2]] and any('hand_' in m.body(int(m.geom_bodyid[g])).name for g in (c.geom1,c.geom2)))
                gap = (.00002 if is_hand_object else .0015)-float(c.dist)
                if gap <= 0: continue
                normal = np.asarray(c.frame[:3]); b1, b2 = map(int, m.geom_bodyid[[c.geom1, c.geom2]])
                p1 = getattr(c, 'point1', c.pos-normal*float(c.dist)/2)
                p2 = getattr(c, 'point2', c.pos+normal*float(c.dist)/2)
                mujoco.mj_jac(m, d, jp, None, p1, b1); mujoco.mj_jac(m, d, j2, None, p2, b2)
                cost += 1e8*gap*gap; grad[frame] -= 2e8*gap*(normal@(j2-jp)[:, dofs])
                worst = max(worst, -float(c.dist))
        calls += 1
        if calls % 20 == 0:
            report = dict(calls=calls, cost=cost, elapsed_seconds=time.time()-started, max_sampled_penetration_m=worst)
            (a.destination/'progress.json').write_text(json.dumps(report, indent=2)); print(json.dumps(report), flush=True)
        return cost/1e4, grad.ravel()/1e4
    initial = baseline.ravel()
    value, gradient = objective(initial)
    directions = [np.sin(np.arange(len(initial))+.37), np.cos(np.arange(len(initial))*.7)]
    checks = []
    for direction in directions:
        direction /= np.linalg.norm(direction); epsilon = 1e-6
        numerical = (objective(initial+epsilon*direction)[0]-objective(initial-epsilon*direction)[0])/(2*epsilon)
        analytic = float(gradient@direction)
        checks.append(dict(analytic=analytic, numerical=numerical, relative_error=abs(analytic-numerical)/max(1., abs(analytic), abs(numerical))))
    (a.destination/'gradient_check.json').write_text(json.dumps(checks, indent=2))
    if max(c['relative_error'] for c in checks) > .03: raise ValueError('Derivative validation failed; no motion written')
    # Cubic B-spline convex-hull bounds enforce joint limits, and bounding
    # every derivative control point bounds velocity over continuous time.
    degree = 3
    knots = np.r_[np.zeros(4), np.arange(12., n-1, 12.), np.full(4, n-1.)]
    count = len(knots)-degree-1
    basis = BSpline.design_matrix(np.arange(n), knots, degree).toarray()
    fps = float(values['fps']); speed = np.deg2rad(90.)/fps
    interval = knots[np.arange(count-1)+degree+1]-knots[np.arange(count-1)+1]
    limits = speed*interval/degree
    difference = np.kron(np.diff(np.eye(count), axis=0), np.eye(width))
    continuity = LinearConstraint(difference, -np.repeat(limits,width), np.repeat(limits,width))
    controls = np.linalg.lstsq(basis,baseline,rcond=None)[0]
    lower,upper=m.jnt_range[joints].T
    # Warm start near the original trajectory, projected onto the same convex
    # box and spline-speed constraints; no change to the final objective.
    for _ in range(10000):
        controls=np.clip(controls,lower,upper)
        for i in range(count-1):
            difference_row=controls[i+1]-controls[i]
            correction=.5*(difference_row-np.clip(difference_row,-limits[i],limits[i]))
            controls[i]+=correction;controls[i+1]-=correction
        if np.max(abs(np.diff(controls,axis=0))-limits[:,None])<1e-8 and np.all(controls>=lower-1e-8) and np.all(controls<=upper+1e-8):break
    else:raise ValueError('Could not construct speed-feasible initialization')
    def spline_objective(flat):
        cost, gradient = objective((basis@flat.reshape(count,width)).ravel())
        return cost, (basis.T@gradient.reshape(n,width)).ravel()
    result = minimize(spline_objective, controls.ravel(), jac=True, method='SLSQP',
                      bounds=[tuple(m.jnt_range[j]) for _ in range(count) for j in joints],
                      constraints=[continuity], options=dict(maxiter=350, ftol=1e-8))
    controls = result.x.reshape(count,width)
    derivative_bound = float(np.max(abs(np.diff(controls,axis=0))*degree/interval[:,None]))
    if derivative_bound > speed+1e-6:
        (a.destination/'failure.json').write_text(json.dumps(dict(reason='Continuous speed bound violated', derivative_bound_rad_frame=derivative_bound)))
        raise ValueError('Infeasible speed constraint: no motion saved')
    candidate = original.copy(); candidate[:, adr] = basis@controls
    np.savez(a.destination/'spline_parameters.npz', knots_frames=knots, controls_rad=controls, degree=degree, fps=fps, joint_qpos_addresses=adr)
    unchanged = np.ones(m.nq, bool); unchanged[adr] = False
    assert np.array_equal(candidate[:, unchanged], original[:, unchanged])
    for path, digest in hashes.items(): assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    for item in a.source.iterdir():
        if item.name in ('scene.xml', 'human_parameters.npz', 'scene_parameters.json', 'retarget_receipt.json', 'hand_model.json', 'environment', 'bottle_parameters.json'):
            (a.destination/item.name).symlink_to(item.resolve(), target_is_directory=item.is_dir())
    np.savez(a.destination/'object_motion.npz',**objects)
    values.update(qpos=candidate, root_translation=candidate[:, :3], root_quaternion_wxyz=candidate[:, 3:7], joint_positions=candidate[:, 7:])
    values.pop('body_positions', None); np.savez(a.destination/'g1_motion.npz', **values)
    receipt = dict(candidate_only=True, accepted=False, source=str(a.source.resolve()), input_sha256=hashes,
                   changed_joint_names=[m.joint(j).name for j in joints], root_object_scene_unchanged=False,root_and_scene_unchanged=True,object_support_translation_m=object_delta.tolist(), legs_and_fingers_modified=True,
                   objective='Observation-driven approach and checked object-relative grasp, full registered-room contacts, planted feet, torso prior and continuous joint-speed constraints; no time-phase labels',
                   code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), source_image_weight=landmarks.weight, source_image_huber_delta_px=landmarks.huber_delta_px, idle_joint_prior_weight=100., finger_joint_prior_weight=100., working_wrist_rotation_weight=3000., foot_support_shift_m=support_shifts, standing_foot_targets=foot_positions.tolist(), room_proxy_coverage=room['coverage'], room_native_contacts=True, spline_degree=degree, spline_knots_frames=knots.tolist(), continuous_speed_bound_deg_s=float(np.degrees(derivative_bound)*fps), solver_success=bool(result.success), solver_message=str(result.message), iterations=int(result.nit), calls=calls,
                   elapsed_seconds=time.time()-started, max_joint_step_deg=float(np.degrees(abs(np.diff(candidate[:, adr], axis=0)).max())),
                   output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
                   pending=['Full synchronized parent/candidate video', 'Independent subframe collision audit', 'Detailed-room collision audit', 'Continuity and foot support', 'Task semantics and grasp support'])
    receipt.update(output_object_motion_sha256=hashlib.sha256((a.destination/'object_motion.npz').read_bytes()).hexdigest(),finger_joint_prior_weight=1e4,working_wrist_rotation_weight='3000 + 100000 * observed contact weight',working_wrist_position_weight='100000 + 10000000 * observed contact weight',torso_rotation_weight=250.,noncontact_clearance_m=.0015,hand_object_clearance_m=.00002,grasp=str(a.grasp.resolve()))
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(receipt, indent=2)); print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
