"""Leg-only exact foot-pose projection from independently audited support.

Root, upper body, fingers, object and environment stay unchanged. This is an
intermediate motion candidate; full collision, continuity and video checks are
required, and pre-existing upper-body failures are not repaired by this step.
"""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'anchor_pose', 'anchor_audit', 'destination'):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    paths = [a.source/n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    paths += [a.anchor_pose, a.anchor_audit, Path(__file__)]
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    audit = json.loads(a.anchor_audit.read_text())
    assert audit['complete'] and audit['single_pose_only']
    assert audit['maximum_proxy_depth_m'] <= 1e-8
    for p in (paths[0], paths[2], a.anchor_pose):
        assert audit['input_sha256'][str(p.resolve())] == hashes[str(p.resolve())]
    for side in ('left', 'right'):
        support = audit['foot_support']['summary'][side]
        assert -1e-8 <= support['minimum_gap_m'] <= .0002
        assert support['maximum_gap_m'] <= .0002
    saved = np.load(a.anchor_pose); frame = int(saved['source_frame'])
    values = dict(np.load(paths[1])); original = values['qpos']; candidate = original.copy()
    assert np.allclose(saved['qpos'][:7], original[frame, :7], atol=1e-9, rtol=0)
    m = mujoco.MjModel.from_xml_path(str(paths[0])); d = mujoco.MjData(m)
    d.qpos[:] = saved['qpos']; mujoco.mj_kinematics(m, d)
    feet = [m.body(side+'_ankle_roll_link').id for side in ('left', 'right')]
    targets = d.xpos[feet].copy(); rotations = d.xmat[feet].reshape(2, 3, 3).copy()
    changed = []; checks = []; failures = []
    for index, side in enumerate(('left', 'right')):
        joints = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
                  and m.joint(j).name.startswith(tuple(side+'_'+part for part in ('hip_', 'knee_', 'ankle_')))]
        assert len(joints) == 6
        adr = m.jnt_qposadr[joints]; changed.extend(map(int, adr)); previous = original[0, adr].copy()
        for f in range(len(candidate)):
            def residual(x):
                d.qpos[:] = candidate[f]; d.qpos[adr] = x; mujoco.mj_kinematics(m, d)
                return np.r_[(d.xpos[feet[index]]-targets[index])*1000,
                             Rotation.from_matrix(d.xmat[feet[index]].reshape(3, 3)@rotations[index].T).as_rotvec()*100]
            fit = least_squares(residual, np.clip(previous, m.jnt_range[joints, 0]+1e-8, m.jnt_range[joints, 1]-1e-8),
                                bounds=(m.jnt_range[joints, 0], m.jnt_range[joints, 1]),
                                max_nfev=150, ftol=1e-12, xtol=1e-12, gtol=1e-12)
            error = residual(fit.x); candidate[f, adr] = fit.x; previous = fit.x.copy()
            row = dict(frame=f, side=side, position_error_m=float(np.linalg.norm(error[:3])/1000),
                       rotation_error_rad=float(np.linalg.norm(error[3:])/100), evaluations=fit.nfev)
            checks.append(row)
            if row['position_error_m'] > 1e-6 or row['rotation_error_rad'] > 1e-5: failures.append(row)
    unchanged = np.ones(m.nq, bool); unchanged[changed] = False
    assert np.array_equal(candidate[:, unchanged], original[:, unchanged])
    max_step = float(np.degrees(np.abs(np.diff(candidate[:, changed], axis=0))).max())
    for p, digest in hashes.items(): assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest
    a.destination.mkdir(parents=True, exist_ok=False)
    report = dict(candidate_only=True, accepted=False, source=str(a.source.resolve()), input_sha256=hashes,
                  root_upper_body_fingers_object_scene_unchanged=True, fixed_foot_targets_m=targets.tolist(),
                  fixed_foot_rotations=rotations.tolist(), anchor_frame=frame, checks=checks,
                  failed_pose_checks=failures, max_leg_joint_step_deg=max_step,
                  pending=['Full source and registered-room collisions', 'Subframe foot support and continuity',
                           'Full synchronized parent/candidate video', 'Pre-existing hand/grasp failures remain'])
    if failures or max_step > 3.1:
        (a.destination/'failure.json').write_text(json.dumps(report, indent=2))
        raise ValueError('Foot projection failed pose or continuity checks; no trajectory written')
    for item in a.source.iterdir():
        if item.name in ('scene.xml', 'object_motion.npz', 'human_parameters.npz', 'scene_parameters.json',
                         'retarget_receipt.json', 'hand_model.json', 'environment', 'bottle_parameters.json'):
            (a.destination/item.name).symlink_to(item.resolve(), target_is_directory=item.is_dir())
    values.update(qpos=candidate, root_translation=candidate[:, :3], root_quaternion_wxyz=candidate[:, 3:7], joint_positions=candidate[:, 7:])
    values.pop('body_positions', None)
    np.savez(a.destination/'g1_motion.npz', **values)
    report['output_motion_sha256'] = hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest()
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(frames=len(candidate), max_leg_joint_step_deg=max_step, failed_pose_checks=len(failures))), flush=True)


if __name__ == '__main__':
    main()
