"""Fit observed image-space approach and a checked relative grasp.

Continuous recorded contact cues only; no phase labels. Fixed translated root, torso,
legs, left arm, environment and object trajectory. Root displacement comes from a hashed reach audit. Diagnostic candidate only.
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
    for name in ('source', 'prior', 'alignment', 'anchor', 'destination', 'reach_audit'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    paths = [a.source/n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz', 'contact_targets.json')]
    proof = paths[0].resolve().parent/'collision_scene_receipt.json'
    paths += [proof, a.anchor/'pose_polish.json', a.anchor/'polished_pose.npz', Path(__file__)]
    paths.append(a.reach_audit)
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
    reach = json.loads(a.reach_audit.read_text())
    for path, digest in reach['input_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    placement = reach['horizontal_translation_diagnostic']
    assert placement['solver_success'] and placement['minimum_bound_slack_m'] >= -1e-8
    shift = np.asarray(placement['translation_m'])
    assert shift.shape == (3,) and shift[2] == 0 and np.linalg.norm(shift) < .1
    result[:, :3] += shift
    objects = np.load(paths[2]); cue = json.loads(paths[3].read_text()); weights = np.asarray(cue['contact_weight'])
    grip = np.load(paths[6])['qpos']; assert grip.shape == original[0].shape
    arms = [j for j in range(m.njnt) if m.joint(j).name.startswith(('right_shoulder_', 'right_elbow_', 'right_wrist_'))]
    fingers = [j for j in range(m.njnt) if m.joint(j).name.startswith('right_hand_')]
    assert len(arms) == 7 and len(fingers) == 7 and len(weights) == len(result)
    qa, fa = m.jnt_qposadr[arms], m.jnt_qposadr[fingers]
    result[:, fa] = (1-weights[:, None])*original[:, fa]+weights[:, None]*grip[fa]
    wrist = m.body('right_wrist_yaw_link').id; shoulder = m.body('right_shoulder_pitch_link').id
    oid = m.body('demo_object').id; mc = m.body_mocapid[oid]
    mutable = {g for g in range(m.ngeom) if belongs(m, int(m.geom_bodyid[g]), shoulder)}
    relative = anchor['object_relative_wrist']; rows = []; started = time.monotonic()
    landmarks=SourceLandmarks(m,a.alignment,a.prior,len(result));landmarks.weight=.02
    hashes.update(landmarks.input_sha256);dofs=m.jnt_dofadr[arms]
    a.destination.mkdir(parents=True, exist_ok=False)
    for frame in range(len(result)):
        fixed = result[frame].copy(); d.qpos[:] = fixed; kin(m, d)
        previous_rotation = d.xmat[wrist].reshape(3, 3).copy()
        object_rotation = Rotation.from_quat(objects['quaternion_wxyz'][frame][[1, 2, 3, 0]]).as_matrix()
        target = np.asarray(cue['working_wrist_targets'][frame])
        # Contact targets retain the fixed object's recorded path, not the
        # object's location in the old single-pose source scene.
        grasp_position = objects['position'][frame]+object_rotation@relative['position']
        if weights[frame] >= 1-1e-8:
            assert np.linalg.norm(target-grasp_position) < 1e-6, 'Recorded contact target differs from checked grasp'
        target_rotation = Slerp([0, 1], Rotation.from_matrix([previous_rotation, object_rotation@relative['rotation']]))([weights[frame]]).as_matrix()[0]
        lower, upper = m.jnt_range[arms, 0].copy(), m.jnt_range[arms, 1].copy()
        if frame:
            lower = np.maximum(lower, result[frame-1, qa]-np.radians(3.00001))
            upper = np.minimum(upper, result[frame-1, qa]+np.radians(3.00001))
        seed = np.clip(original[frame, qa] if frame == 0 else result[frame-1, qa], lower, upper)
        def state(x):
            d.qpos[:] = fixed; d.qpos[qa] = x
            d.mocap_pos[mc] = objects['position'][frame]; d.mocap_quat[mc] = objects['quaternion_wxyz'][frame]; kin(m, d)
            error = d.xpos[wrist]-target
            angle = Rotation.from_matrix(d.xmat[wrist].reshape(3, 3)@target_rotation.T).as_rotvec()
            pairs = {}
            def collect():
                for c in stable_contacts(m, d):
                    pair = tuple(sorted((int(c.geom1), int(c.geom2))))
                    if any(g in mutable for g in pair): pairs[pair] = min(pairs.get(pair, .002), float(c.dist))
            collect()
            endpoint = d.qpos.copy()
            if frame:
                velocity = np.zeros(m.nv); mujoco.mj_differentiatePos(m, velocity, 1., result[frame-1], endpoint)
                q0, q1 = objects['quaternion_wxyz'][frame-1], objects['quaternion_wxyz'][frame]
                if q0@q1 < 0: q1 = -q1
                for fraction in (.25, .5, .75):
                    d.qpos[:] = result[frame-1]; mujoco.mj_integratePos(m, d.qpos, velocity, fraction)
                    d.mocap_pos[mc] = (1-fraction)*objects['position'][frame-1]+fraction*objects['position'][frame]
                    q = (1-fraction)*q0+fraction*q1; d.mocap_quat[mc] = q/np.linalg.norm(q); kin(m, d); collect()
            d.qpos[:]=endpoint;d.mocap_pos[mc]=objects['position'][frame];d.mocap_quat[mc]=objects['quaternion_wxyz'][frame];kin(m,d)
            return error, angle, pairs
        def objective(x):
            error, angle, _ = state(x)
            image_cost,_=landmarks.evaluate(m,d,frame,dofs)
            return image_cost+1e6*weights[frame]*float(error@error)+100*weights[frame]*float(angle@angle)+.1*float((x-original[frame, qa])@(x-original[frame, qa]))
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
        result[frame, qa] = best; error, angle, pairs = state(best)
        rows.append(dict(frame=frame, position_error_m=float(np.linalg.norm(error)), rotation_error_rad=float(np.linalg.norm(angle)),
                         source_image_cost=float(landmarks.evaluate(m,d,frame,dofs)[0]),
                         contact_position_tolerance_m=float(.0002+1-weights[frame]),
                         contact_angle_tolerance_rad=float(.005+np.pi*(1-weights[frame])),
                         pose_constraints_pass=bool(np.linalg.norm(error)<=.0002+1-weights[frame] and np.linalg.norm(angle)<=.005+np.pi*(1-weights[frame])),
                         contact_weight=float(weights[frame]), maximum_penetration_m=max([0.]+[-v for v in pairs.values()]), attempts=attempts))
        if frame%10 == 0 or frame == len(result)-1:
            progress=dict(frame=frame, frames=len(result), latest=rows[-1], elapsed_seconds=time.monotonic()-started)
            (a.destination/'progress.json').write_text(json.dumps(progress, indent=2)); print(json.dumps(progress), flush=True)
    for path, digest in hashes.items(): assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    for name in ('scene.xml', 'object_motion.npz', 'human_parameters.npz', 'scene_parameters.json', 'retarget_receipt.json', 'hand_model.json', 'environment', 'contact_targets.json'):
        item=a.source/name
        if item.exists(): (a.destination/name).symlink_to(item.resolve(), target_is_directory=item.is_dir())
    values.update(qpos=result, joint_positions=result[:, 7:]); values.pop('body_positions', None)
    np.savez(a.destination/'g1_motion.npz', **values)
    (a.destination/'frame_checks.json').write_text(json.dumps(rows, indent=2))
    receipt=dict(accepted=False, candidate_only=True, input_sha256=hashes, source=str(a.source),
                 output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
                 torso_legs_left_arm_scene_object_timing_unchanged=True,
                 constant_root_translation_m=shift.tolist(),
                 root_translation_reason='Documented arm-only failures and geometric reach upper bound; horizontal placement diagnostic only.',
                 limitations=['Approach depth is unobserved: image-space guidance replaces inferred 3D approach penalties. Strong contact uses continuous tight relative-pose constraints; feasibility still requires audit.',
                              'Full independent collision, support, continuity, alignment and video review required.'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__': main()
