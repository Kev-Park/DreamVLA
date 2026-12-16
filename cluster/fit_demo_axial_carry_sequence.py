"""Fit a fixed bottle grasp while permitting continuous axial object rotation.

Continuous recorded contact cues only; no phase labels. Fixed root and leg joints,
left-arm joints, environment and object position. Axial bottle orientation is
an optimized, continuous degree of freedom; this is a diagnostic candidate.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation, Slerp
from demo_box_separation import stable_contacts
from demo_source_landmark_objective import SourceLandmarks
from fit_demo_dreamcontrol_hands import kin, belongs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'prior', 'alignment', 'anchor', 'destination', 'pose_probe'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    paths = [a.source/n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz', 'contact_targets.json')]
    proof = paths[0].resolve().parent/'collision_scene_receipt.json'
    paths += [proof, a.anchor/'pose_polish.json', a.anchor/'polished_pose.npz', Path(__file__)]
    paths += [a.pose_probe/'report.json', a.pose_probe/'azimuth_-30.0_source.npz']
    hashes = {str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    integrated = json.loads(proof.read_text()); anchor = json.loads(paths[5].read_text())
    assert integrated['complete'] and integrated['moving_geometry_and_sampled_kinematics_preserved']
    assert integrated['output_scene_sha256'] == hashes[str(paths[0].resolve())]
    assert anchor['single_pose_checks_pass'] and not anchor['accepted_trajectory']
    for path, digest in anchor['input_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    m = mujoco.MjModel.from_xml_path(str(paths[0])); d = mujoco.MjData(m)
    m.opt.disableflags = 0; m.opt.ccd_tolerance = 1e-10; m.opt.ccd_iterations = 200
    m.geom_margin[:] = np.maximum(m.geom_margin, .002); m.pair_margin[:] = np.maximum(m.pair_margin, .002)
    values = dict(np.load(paths[1])); original = values['qpos']; result = original.copy()
    objects = dict(np.load(paths[2])); original_quats=objects['quaternion_wxyz'].copy(); twists=np.zeros(len(result)); cue = json.loads(paths[3].read_text()); weights = np.asarray(cue['contact_weight'])
    grip = np.load(paths[6])['qpos']; assert grip.shape == original[0].shape
    probe=json.loads((a.pose_probe/'report.json').read_text())
    for path,digest in probe['input_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    checked=next(t for t in probe['trials'] if t['name']=='azimuth_-30.0_source')
    assert checked['position_error_m']<1e-6 and checked['rotation_error_rad']<1e-5 
    assert all({c['geom1'],c['geom2']}=={'pelvis_contour_link','right_hip_roll_link'} for c in checked['contacts'])
    seed_pose=np.load(a.pose_probe/'azimuth_-30.0_source.npz')['qpos']
    arms = [j for j in range(m.njnt) if m.joint(j).name.startswith(('waist_', 'right_shoulder_', 'right_elbow_', 'right_wrist_'))]
    fingers = [j for j in range(m.njnt) if m.joint(j).name.startswith('right_hand_')]
    assert len(arms) == 10 and len(fingers) == 7 and len(weights) == len(result)
    qa, fa = m.jnt_qposadr[arms], m.jnt_qposadr[fingers]
    result[:, fa] = (1-weights[:, None])*original[:, fa]+weights[:, None]*grip[fa]
    wrist = m.body('right_wrist_yaw_link').id; shoulder = m.body('right_shoulder_pitch_link').id
    oid = m.body('demo_object').id; mc = m.body_mocapid[oid]
    torso=int(m.jnt_bodyid[m.joint('waist_yaw_joint').id])
    mutable = {g for g in range(m.ngeom) if belongs(m, int(m.geom_bodyid[g]), torso)}
    old_relative = anchor['object_relative_wrist']
    relative={k:np.asarray(v) for k,v in old_relative.items()}
    assert set(relative)=={'position','rotation'}
    rows = []; started = time.monotonic()
    landmarks=SourceLandmarks(m,a.alignment,a.prior,len(result));landmarks.weight=.02
    hashes.update(landmarks.input_sha256);dofs=m.jnt_dofadr[arms]
    a.destination.mkdir(parents=True, exist_ok=False)
    anchor_frame = int(probe['frame'])
    assert 0 <= anchor_frame < len(result) and weights[anchor_frame] >= 1-1e-8
    order = list(range(anchor_frame, len(result))) + list(range(anchor_frame-1, -1, -1))
    for step, frame in enumerate(order):
        neighbor = None if step == 0 else (frame-1 if frame > anchor_frame else frame+1)
        fixed = result[frame].copy(); d.qpos[:] = fixed; kin(m, d)
        previous_rotation = d.xmat[wrist].reshape(3, 3).copy()
        object_rotation = Rotation.from_quat(original_quats[frame][[1, 2, 3, 0]]).as_matrix()
        lower, upper = m.jnt_range[arms, 0].copy(), m.jnt_range[arms, 1].copy()
        if neighbor is not None:
            lower = np.maximum(lower, result[neighbor, qa]-np.radians(3.00001))
            upper = np.minimum(upper, result[neighbor, qa]+np.radians(3.00001))
        twist_lower,twist_upper=np.radians([-35.,35.])
        if neighbor is not None:
            twist_lower=max(twist_lower,twists[neighbor]-np.radians(1.))
            twist_upper=min(twist_upper,twists[neighbor]+np.radians(1.))
        lower=np.r_[lower,twist_lower];upper=np.r_[upper,twist_upper]
        seed=np.clip(np.r_[seed_pose[qa],np.radians(checked['azimuth_deg'])] if neighbor is None else np.r_[result[neighbor,qa],twists[neighbor]],lower,upper)
        def state(x):
            d.qpos[:] = fixed; d.qpos[qa] = x[:-1]
            rotated=object_rotation@Rotation.from_rotvec([0,0,x[-1]]).as_matrix()
            quaternion=Rotation.from_matrix(rotated).as_quat()[[3,0,1,2]]
            target=np.asarray(cue['working_wrist_targets'][frame])+weights[frame]*(rotated-object_rotation)@relative['position']
            target_rotation=Slerp([0,1],Rotation.from_matrix([previous_rotation,rotated@relative['rotation']]))([weights[frame]]).as_matrix()[0]
            d.mocap_pos[mc] = objects['position'][frame]; d.mocap_quat[mc] = quaternion; kin(m, d)
            error = d.xpos[wrist]-target
            angle = Rotation.from_matrix(d.xmat[wrist].reshape(3, 3)@target_rotation.T).as_rotvec()
            pairs = {}
            def collect():
                for c in stable_contacts(m, d):
                    pair = tuple(sorted((int(c.geom1), int(c.geom2))))
                    if any(g in mutable for g in pair): pairs[pair] = min(pairs.get(pair, .002), float(c.dist))
            collect()
            endpoint = d.qpos.copy()
            if neighbor is not None:
                velocity = np.zeros(m.nv); mujoco.mj_differentiatePos(m, velocity, 1., result[neighbor], endpoint)
                q0, q1 = objects['quaternion_wxyz'][neighbor], quaternion
                if q0@q1 < 0: q1 = -q1
                for fraction in (.25, .5, .75):
                    d.qpos[:] = result[neighbor]; mujoco.mj_integratePos(m, d.qpos, velocity, fraction)
                    d.mocap_pos[mc] = (1-fraction)*objects['position'][neighbor]+fraction*objects['position'][frame]
                    q = (1-fraction)*q0+fraction*q1; d.mocap_quat[mc] = q/np.linalg.norm(q); kin(m, d); collect()
            d.qpos[:]=endpoint;d.mocap_pos[mc]=objects['position'][frame];d.mocap_quat[mc]=quaternion;kin(m,d)
            return error, angle, pairs
        def objective(x):
            error, angle, _ = state(x)
            image_cost,_=landmarks.evaluate(m,d,frame,dofs)
            return 2*x[-1]**2+20*(x[-1]-(twists[neighbor] if neighbor is not None else x[-1]))**2+image_cost+1e6*weights[frame]*float(error@error)+100*weights[frame]*float(angle@angle)+.1*float((x[:-1]-original[frame, qa])@(x[:-1]-original[frame, qa]))
        known = set(state(seed)[2]); best = seed.copy(); attempts = []
        for attempt in range(3):
            ordered = sorted(known)
            def clearance(x):
                error,angle,pairs = state(x)
                position_tolerance=.0002+(1-weights[frame])
                angle_tolerance=.005+np.pi*(1-weights[frame])
                return np.r_[(position_tolerance/np.sqrt(3)-error)*1000,(position_tolerance/np.sqrt(3)+error)*1000,
                             (angle_tolerance/np.sqrt(3)-angle)*100,(angle_tolerance/np.sqrt(3)+angle)*100,
                             np.asarray([pairs.get(pair, .002)+1e-8 for pair in ordered])*1000]
            fit = minimize(objective, best, method='SLSQP', bounds=list(zip(lower, upper)),
                           constraints=[dict(type='ineq', fun=clearance)],
                           options=dict(maxiter=45, ftol=1e-6, eps=1e-6))
            error, angle, pairs = state(fit.x); depth = max([0.]+[-v for v in pairs.values()])
            attempts.append(dict(solver_success=bool(fit.success), maximum_penetration_m=depth))
            if depth <= 1e-7 or depth < max([0.]+[-v for v in state(best)[2].values()]): best = fit.x.copy()
            new = set(pairs)-known; known.update(new)
            if not new: break
        result[frame, qa] = best[:-1]; twists[frame]=best[-1]
        rotated=object_rotation@Rotation.from_rotvec([0,0,best[-1]]).as_matrix()
        objects['quaternion_wxyz'][frame]=Rotation.from_matrix(rotated).as_quat()[[3,0,1,2]]
        error, angle, pairs = state(best)
        rows.append(dict(frame=frame, bottle_axial_rotation_deg=float(np.degrees(best[-1])), position_error_m=float(np.linalg.norm(error)), rotation_error_rad=float(np.linalg.norm(angle)),
                         source_image_cost=float(landmarks.evaluate(m,d,frame,dofs)[0]),
                         contact_position_tolerance_m=float(.0002+1-weights[frame]),
                         contact_angle_tolerance_rad=float(.005+np.pi*(1-weights[frame])),
                         pose_constraints_pass=bool(np.linalg.norm(error)<=.0002+1-weights[frame] and np.linalg.norm(angle)<=.005+np.pi*(1-weights[frame])),
                         contact_weight=float(weights[frame]), maximum_penetration_m=max([0.]+[-v for v in pairs.values()]), attempts=attempts))
        if step%10 == 0 or step == len(result)-1:
            progress=dict(completed_frames=step+1, frame=frame, frames=len(result), latest=rows[-1], elapsed_seconds=time.monotonic()-started)
            (a.destination/'progress.json').write_text(json.dumps(progress, indent=2)); print(json.dumps(progress), flush=True)
    for path, digest in hashes.items(): assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    for name in ('scene.xml', 'human_parameters.npz', 'scene_parameters.json', 'retarget_receipt.json', 'hand_model.json', 'environment', 'contact_targets.json'):
        item=a.source/name
        if item.exists(): (a.destination/name).symlink_to(item.resolve(), target_is_directory=item.is_dir())
    values.update(qpos=result, joint_positions=result[:, 7:]); values.pop('body_positions', None)
    np.savez(a.destination/'g1_motion.npz', **values)
    np.savez(a.destination/'object_motion.npz', **objects)
    rows.sort(key=lambda row: row['frame'])
    (a.destination/'frame_checks.json').write_text(json.dumps(rows, indent=2))
    receipt=dict(accepted=False, candidate_only=True, input_sha256=hashes, source=str(a.source),
                 output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
                 root_legs_left_arm_joint_angles_scene_object_position_timing_unchanged=True,
                 object_axial_orientation_modified=True, fixed_object_relative_grasp=old_relative,
                 output_object_sha256=hashlib.sha256((a.destination/'object_motion.npz').read_bytes()).hexdigest(),
                 maximum_object_axial_rotation_deg=float(np.max(np.abs(np.degrees(twists)))),
                 torso_and_right_arm_modified=True, initial_object_axial_rotation_deg=checked['azimuth_deg'],
                 unchanged_seed_lower_body_overlap_m=checked['max_penetration_m'],
                 solve_order=order, anchor_frame=anchor_frame,
                 limitations=['Approach depth is unobserved: image-space guidance replaces inferred 3D approach penalties. Strong contact uses continuous tight relative-pose constraints; feasibility still requires audit.',
                              'Bottle axial orientation is adjusted with a fixed object-relative grasp, not hand sliding. Optical source orientation uncertainty and physical grasp remain to be reviewed.',
                              'Full independent collision, support, continuity, alignment and video review required.'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__': main()
