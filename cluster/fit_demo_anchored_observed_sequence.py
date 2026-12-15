"""Observation-guided whole-clip candidate with exact stance and checked grasp.

Room, object and camera stay fixed. Contact proximity is continuous and derived
from observations/object displacement, not hand-labelled task phases. Neither
solver convergence nor this candidate receipt constitutes acceptance.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation, Slerp
from demo_box_separation import stable_contacts
from demo_fit_room_proxies import build
from demo_source_landmark_objective import SourceLandmarks
from fit_demo_dreamcontrol_hands import kin, belongs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'alignment', 'registration', 'room_glb', 'tracking', 'anchor', 'destination'):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    paths = [a.source/name for name in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    paths += [a.alignment, a.registration, a.room_glb, a.tracking,
              a.anchor/'exact_grip_pose.npz', a.anchor/'exact_grip_pose.json', a.anchor/'room/room_hull_audit.json',
              Path(__file__), Path(__file__).with_name('demo_fit_room_proxies.py'), Path(__file__).with_name('demo_box_separation.py')]
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    anchor = json.loads(paths[8].read_text()); support = json.loads(paths[9].read_text())
    assert anchor['complete'] and anchor['static_gravity_feasible'] and anchor['source_maximum_penetration_m'] <= 1e-8
    assert anchor['wrist_position_error_m'] < 1e-5 and anchor['wrist_orientation_error_rad'] < 1e-4
    assert support['complete'] and support['single_pose_only'] and support['maximum_proxy_depth_m'] < 1e-7
    assert len(support['support_distance_controls']) == 15
    for p in paths[:3]:
        assert anchor['input_sha256'][str(p.resolve())] == hashes[str(p.resolve())]
        assert support['input_sha256'][str(p.resolve())] == hashes[str(p.resolve())]
    assert support['input_sha256'][str(paths[7].resolve())] == hashes[str(paths[7].resolve())]
    saved = np.load(paths[7]); anchor_q = saved['qpos']; anchor_frame = int(saved['source_frame'])
    values = dict(np.load(paths[1])); original = values['qpos']; objects = dict(np.load(paths[2]))
    n = len(original); fps = float(values['fps']); assert n == len(objects['position'])
    registration = json.loads(a.registration.read_text()); room_rotation = np.asarray(registration['rigid_transform']['rotation'])
    up = room_rotation.T@np.array([0., 0., 1.]); shift = np.asarray(anchor['root_displacement_m'])
    assert abs(shift@up) < 1e-8 and np.linalg.norm(shift) <= .15
    assert np.allclose(anchor_q[:3], original[anchor_frame, :3]+shift, atol=1e-9, rtol=0)
    model = mujoco.MjModel.from_xml_path(str(paths[0])); data = mujoco.MjData(model)
    data.qpos[:] = anchor_q; mujoco.mj_kinematics(model, data)
    feet = [model.body(side+'_ankle_roll_link').id for side in ('left', 'right')]
    feet_pos = data.xpos[feet].copy(); feet_rot = data.xmat[feet].reshape(2, 3, 3).copy()
    for i, side in enumerate(('left', 'right')):
        gap = support['foot_support']['summary'][side]['maximum_gap_m']; assert 0 <= gap < .03
        feet_pos[i] += up*(.0001-gap)
    difference = np.diff(np.eye(n), n=2, axis=0)
    root_xyz = np.linalg.solve(np.eye(n)+10*difference.T@difference, original[:, :3])+shift
    root_rot = Rotation.from_quat(original[:, [4, 5, 6, 3]]); reference = root_rot[0]
    relative = (reference.inv()*root_rot).as_rotvec(); assert np.linalg.norm(relative, axis=1).max() < np.pi-.1
    smooth_rot = reference*Rotation.from_rotvec(np.linalg.solve(np.eye(n)+difference.T@difference, relative))
    angular_change = np.degrees((smooth_rot*root_rot.inv()).magnitude())
    assert angular_change.max() < 5.
    a.destination.mkdir(parents=True, exist_ok=False)
    leg_trials = []; leg_addresses = []
    for height in (-.015, -.025, -.035):
        candidate = original.copy(); candidate[:, :3] = root_xyz+up*height
        candidate[:, 3:7] = smooth_rot.as_quat()[:, [3, 0, 1, 2]]
        assert np.linalg.norm(candidate[:, :3]-original[:, :3]-shift, axis=1).max() < .05
        checks = []; leg_addresses = []
        for index, side in enumerate(('left', 'right')):
            joints = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
                      and model.joint(j).name.startswith(tuple(side+'_'+part for part in ('hip_', 'knee_', 'ankle_')))]
            assert len(joints) == 6
            addresses = model.jnt_qposadr[joints]; leg_addresses.extend(map(int, addresses)); previous = anchor_q[addresses].copy()
            for frame in range(n):
                def foot_error(x):
                    data.qpos[:] = candidate[frame]; data.qpos[addresses] = x; mujoco.mj_kinematics(model, data)
                    return np.r_[(data.xpos[feet[index]]-feet_pos[index])*1000,
                                 Rotation.from_matrix(data.xmat[feet[index]].reshape(3, 3)@feet_rot[index].T).as_rotvec()*100]
                options = []
                for seed in (previous, original[frame, addresses]):
                    fit = least_squares(foot_error, np.clip(seed, model.jnt_range[joints, 0]+1e-8, model.jnt_range[joints, 1]-1e-8),
                                        bounds=(model.jnt_range[joints, 0], model.jnt_range[joints, 1]), max_nfev=150,
                                        ftol=1e-12, xtol=1e-12, gtol=1e-12)
                    error = foot_error(fit.x); options.append((float(error@error), fit.x.copy(), error.copy()))
                _, x, error = min(options, key=lambda item: item[0]); candidate[frame, addresses] = x; previous = x
                checks.append(dict(frame=frame, side=side, position_error_m=float(np.linalg.norm(error[:3])/1000), rotation_error_rad=float(np.linalg.norm(error[3:])/100)))
        step = float(np.degrees(abs(np.diff(candidate[:, leg_addresses], axis=0))).max())
        failures = [row for row in checks if row['position_error_m'] > 1e-6 or row['rotation_error_rad'] > 1e-5]
        leg_trials.append(dict(root_height_shift_m=height, failed_pose_checks=failures, max_leg_step_deg=step))
        print(json.dumps(dict(stage='stance', height_m=height, failed_poses=len(failures), max_leg_step_deg=step)), flush=True)
        if not failures and step <= 3.1: break
    (a.destination/'stance_checks.json').write_text(json.dumps(dict(trials=leg_trials, fixed_foot_targets_m=feet_pos.tolist(), fixed_foot_rotations=feet_rot.tolist()), indent=2))
    if failures or step > 3.1: raise ValueError('No bounded stance passed; no motion written')
    native = model
    mutable_names = [model.geom(g).name for g in range(model.ngeom) if belongs(model, int(model.geom_bodyid[g]), model.body('pelvis').id) and (model.geom_contype[g] or model.geom_conaffinity[g])]
    model, room = build(paths[0], a.room_glb, a.registration, candidate, mutable_names, native_contacts=True)
    model.opt.disableflags = 0; model.opt.ccd_tolerance = 1e-10; model.opt.ccd_iterations = 200
    model.geom_margin[:] = np.maximum(model.geom_margin, .002); model.pair_margin[:] = np.maximum(model.pair_margin, .002)
    data = mujoco.MjData(model)
    arm = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and model.joint(j).name.startswith(('waist_', 'right_shoulder_', 'right_elbow_', 'right_wrist_'))]
    fingers = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and model.joint(j).name.startswith('right_hand_')]
    idle = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and model.joint(j).name.startswith(('left_shoulder_', 'left_elbow_', 'left_wrist_', 'left_hand_'))]
    assert len(arm) == 10 and len(fingers) == 7 and len(idle) == 14
    adr = model.jnt_qposadr[arm]; finger_adr = model.jnt_qposadr[fingers]; idle_adr = model.jnt_qposadr[idle]
    candidate[:, idle_adr] = original[0, idle_adr]
    wrist = model.body('right_wrist_yaw_link').id; torso = model.body('torso_link').id; oid = model.body('demo_object').id; mc = model.body_mocapid[oid]
    data.qpos[:] = anchor_q; data.mocap_pos[mc] = objects['position'][anchor_frame]; data.mocap_quat[mc] = objects['quaternion_wxyz'][anchor_frame]; kin(model, data)
    object_r = data.xmat[oid].reshape(3, 3)
    grip_p = object_r.T@(data.xpos[wrist]-data.xpos[oid]); grip_r = object_r.T@data.xmat[wrist].reshape(3, 3)
    landmarks = SourceLandmarks(model, a.alignment, a.source, n); hashes.update(landmarks.input_sha256)
    mapping = list(json.loads(a.alignment.read_text())['mapping'].values()); observed = landmarks.detector[:, mapping.index('right_wrist_yaw_link')]
    boxes = np.asarray(json.loads(a.tracking.read_text())['boxes_xywh']); assert boxes.shape == (n, 4) and observed[:, 2].min() > .5
    gap = np.linalg.norm(np.maximum(np.maximum(boxes[:, :2]-observed[:, :2], observed[:, :2]-boxes[:, :2]-boxes[:, 2:]), 0), axis=1)
    proximity = np.exp(-.5*(np.maximum(gap-gap[anchor_frame], 0)/20.)**2)
    height_delta = (objects['position']-objects['position'][0])@up
    airborne = np.clip(height_delta/.01, 0, 1); airborne = airborne**2*(3-2*airborne)
    contact = np.maximum(proximity, airborne)
    max_finger_change = float(np.max(abs(anchor_q[finger_adr]-original[0, finger_adr])))
    rate = min(1., np.deg2rad(90)/fps/max(max_finger_change, 1e-8))
    for frame in range(n-2, -1, -1): contact[frame] = max(contact[frame], contact[frame+1]-rate)
    for frame in range(1, n): contact[frame] = max(contact[frame], contact[frame-1]-rate)
    candidate[:, finger_adr] = original[0, finger_adr]+contact[:, None]*(anchor_q[finger_adr]-original[0, finger_adr])
    data.qpos[:] = original[0]; kin(model, data); initial_rotation = data.xmat[wrist].reshape(3, 3).copy()
    grip_world_rotations=[Rotation.from_quat(q[[1,2,3,0]]).as_matrix()@grip_r for q in objects['quaternion_wxyz']]
    rotation_span=max(Rotation.from_matrix(initial_rotation.T@rotation).magnitude() for rotation in grip_world_rotations)
    orientation_rate=min(1.,np.deg2rad(90)/fps/max(rotation_span,1e-8))
    orientation_contact=contact.copy()
    for frame in range(n-2,-1,-1):orientation_contact[frame]=max(orientation_contact[frame],orientation_contact[frame+1]-orientation_rate)
    for frame in range(1,n):orientation_contact[frame]=max(orientation_contact[frame],orientation_contact[frame-1]-orientation_rate)
    anchor_world = objects['position'][anchor_frame]+Rotation.from_quat(objects['quaternion_wxyz'][anchor_frame][[1, 2, 3, 0]]).as_matrix()@grip_p
    pixel = landmarks.K@(landmarks.rotation@anchor_world+landmarks.offset); pixel_offset = pixel[:2]/pixel[2]-observed[anchor_frame, :2]
    targets = []
    for frame in range(n):
        data.qpos[:] = original[frame]; kin(model, data)
        camera = landmarks.rotation@data.xpos[wrist]+landmarks.offset
        ray = np.linalg.solve(landmarks.K, np.r_[observed[frame, :2]+pixel_offset, 1.])
        approach = landmarks.rotation.T@(ray*(camera[2]/ray[2])-landmarks.offset)
        rotation = Rotation.from_quat(objects['quaternion_wxyz'][frame][[1, 2, 3, 0]]).as_matrix()
        position = (1-contact[frame])*approach+contact[frame]*(objects['position'][frame]+rotation@grip_p)
        orientation = Slerp([0, 1], Rotation.from_matrix([initial_rotation, rotation@grip_r]))([orientation_contact[frame]]).as_matrix()[0]
        targets.append((position, orientation))
    (a.destination/'contact_targets.json').write_text(json.dumps(dict(orientation_contact_weight=orientation_contact.tolist(),orientation_weight_rate_limit=orientation_rate,contact_weight=contact.tolist(), source_wrist_bbox_gap_px=gap.tolist(), finger_weight_rate_limit=rate, object_relative_wrist_position=grip_p.tolist(), object_relative_wrist_rotation=grip_r.tolist(), working_wrist_targets=[x[0].tolist() for x in targets]), indent=2))
    mutable_bodies = {int(model.jnt_bodyid[j]) for j in arm}
    def controllable(pair): return any(belongs(model, int(model.geom_bodyid[g]), body) for g in pair for body in mutable_bodies)
    landmarks.weight=.01
    rows = []; previous = anchor_q[adr].copy(); started = time.monotonic()
    order=list(range(anchor_frame,n))+list(range(anchor_frame-1,-1,-1))
    assert sorted(order)==list(range(n))
    for processed_index, frame in enumerate(order):
        position,orientation=targets[frame]
        if frame==anchor_frame-1:previous=candidate[anchor_frame,adr].copy()
        fixed = candidate[frame].copy(); data.mocap_pos[mc] = objects['position'][frame]; data.mocap_quat[mc] = objects['quaternion_wxyz'][frame]
        def residual(x):
            data.qpos[:] = fixed; data.qpos[adr] = x; kin(model, data)
            return np.r_[(data.xpos[wrist]-position)*1000, Rotation.from_matrix(data.xmat[wrist].reshape(3, 3)@orientation.T).as_rotvec()*100]
        def tilt_cos(): return float((room_rotation@data.xmat[torso].reshape(3, 3)[:, 2])[2])
        def gaps(x):
            residual(x); pairs = {}
            for c in stable_contacts(model, data):
                pair = tuple(sorted((int(c.geom1), int(c.geom2))))
                pairs[pair] = min(pairs.get(pair, float('inf')), float(c.dist))
            return pairs
        lower = model.jnt_range[arm, 0].copy(); upper = model.jnt_range[arm, 1].copy()
        if processed_index: lower = np.maximum(lower, previous-np.deg2rad(3.)); upper = np.minimum(upper, previous+np.deg2rad(3.))
        def warm_residual(x):
            error=residual(x)
            excess=max(0.,np.arccos(np.clip(tilt_cos(),-1,1))-np.radians(10.))
            return np.r_[error[:3], error[3:]*(.05+.95*contact[frame]), excess*1000]
        warm = least_squares(warm_residual, np.clip(previous, lower+1e-9, upper-1e-9), bounds=(lower, upper), max_nfev=80)
        x = warm.x; known = {pair for pair in gaps(x) if controllable(pair)}
        tolerance = np.r_[np.full(3, ((1-contact[frame])*.10+contact[frame]*1e-5)*1000/np.sqrt(3)), np.full(3, ((1-contact[frame])*np.pi+contact[frame]*1e-4)*100/np.sqrt(3))]
        best = None
        for attempt in range(3):
            ordered = sorted(known)
            def clearance(x):
                current = gaps(x)
                return np.array([current.get(pair, .002)-(0. if oid in model.geom_bodyid[list(pair)] else .00002) for pair in ordered])*1000
            def objective(x):
                error = residual(x)
                image_cost,_=landmarks.evaluate(model,data,frame,model.jnt_dofadr[arm])
                return .001*float(error[:3]@error[:3])+(.00005+.00095*contact[frame])*float(error[3:]@error[3:])+.5*float((x-previous)@(x-previous))+10*(1-tilt_cos())+image_cost
            constraints = [dict(type='ineq', fun=lambda x: tolerance-abs(residual(x))), dict(type='ineq', fun=lambda x: (residual(x), tilt_cos()-np.cos(np.radians(10.)))[1])]
            if ordered: constraints.append(dict(type='ineq', fun=clearance))
            fit = minimize(objective, x, method='SLSQP', bounds=list(zip(lower, upper)), constraints=constraints, options=dict(maxiter=80, ftol=1e-9, eps=1e-6))
            x = fit.x; error = residual(x); current = gaps(x)
            depth = max([0.]+[-v for v in current.values()]); tilt = float(np.degrees(np.arccos(np.clip(tilt_cos(), -1, 1))))
            source_depth=max([0.]+[-v for pair,v in current.items() if not any(g in room['ids'] for g in pair)])
            room_depth=max([0.]+[-v for pair,v in current.items() if any(g in room['ids'] for g in pair)])
            violation = max(float(np.max(abs(error)-tolerance)), (tilt-10)*10, source_depth*1000-1e-5, room_depth*1000-1e-4)
            result = dict(source_penetration_m=source_depth,room_proxy_penetration_m=room_depth,frame=frame, solver_success=bool(fit.success), attempts=attempt+1, maximum_penetration_m=depth, torso_tilt_deg=tilt, wrist_position_error_m=float(np.linalg.norm(error[:3])/1000), wrist_rotation_error_rad=float(np.linalg.norm(error[3:])/100), constraint_violation_scaled=violation)
            if best is None or violation < best[0]: best = (violation, x.copy(), result)
            if violation <= 1e-5: break
            known.update(pair for pair in current if controllable(pair))
        _, previous, row = best; candidate[frame, adr] = previous; rows.append(row)
        if frame % 10 == 0 or frame == n-1:
            progress = dict(processed_frames=processed_index+1,frame=frame, frames=n, elapsed_seconds=time.monotonic()-started, failed_frames=sum(r['constraint_violation_scaled'] > 1e-5 for r in rows), latest=row)
            (a.destination/'progress.json').write_text(json.dumps(progress, indent=2)); print(json.dumps(progress), flush=True)
    assert np.isfinite(candidate).all()
    for path, digest in hashes.items(): assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    for item in a.source.iterdir():
        if item.name in ('scene.xml', 'object_motion.npz', 'human_parameters.npz', 'scene_parameters.json', 'retarget_receipt.json', 'hand_model.json', 'environment', 'bottle_parameters.json'):
            (a.destination/item.name).symlink_to(item.resolve(), target_is_directory=item.is_dir())
    values.update(qpos=candidate, root_translation=candidate[:, :3], root_quaternion_wxyz=candidate[:, 3:7], joint_positions=candidate[:, 7:]); values.pop('body_positions', None)
    np.savez(a.destination/'g1_motion.npz', **values)
    (a.destination/'frame_checks.json').write_text(json.dumps(sorted(rows,key=lambda row:row['frame']), indent=2))
    receipt = dict(solve_order='Checked contact anchor forward, then backward to beginning; identical objective and constraints at every frame',contact_cue='Detector confidence qualifies observations; geometric proximity is not attenuated by confidence. Wrist orientation anticipates contact subject to90deg/s orientation cue rate.',approach_tolerances='Continuous contact-dependent bounds: 10cm/180deg at zero cue to10um/0.0001rad at full cue; observed-image objective throughout',numerical_depth_bounds_m={'source':1e-8,'room_proxy':1e-7},candidate_only=True, accepted=False, source=str(a.source.resolve()), input_sha256=hashes, object_scene_camera_unchanged=True, root_constant_displacement_m=(shift+up*height).tolist(), root_translation_smoothing_weight=10., root_orientation_smoothing_weight=1., max_root_rotation_change_deg=float(angular_change.max()), fixed_foot_targets_m=feet_pos.tolist(), fixed_foot_rotations=feet_rot.tolist(), stance_trials=leg_trials, idle_arm='First source-frame joint configuration', working_grip='Independently checked anchor; continuous observation-based proximity and object lift cue', frames=n, failed_frame_checks=sum(r['constraint_violation_scaled'] > 1e-5 for r in rows), max_joint_step_deg=float(np.degrees(abs(np.diff(candidate[:, 7:], axis=0))).max()), room_proxy_coverage=room['coverage'], output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(), pending=['Full synchronized parent/candidate video', 'Independent120Hz collisions and certified support', 'All-frame grasp and motion-continuity audits', 'Source semantics; no dynamics certificate'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(dict(complete=True, accepted=False, frames=n, failed_frame_checks=receipt['failed_frame_checks'])), flush=True)


if __name__ == '__main__': main()
