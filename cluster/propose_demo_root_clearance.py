"""Propose a small constant G1 root translation after an arm-only clearance test.

Uses the measured rebuilt-room support penetration, keeps joints and the object
track unchanged, and never promotes the result. All contact checks must be rerun.
"""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'replay_receipt', 'room_audit', 'destination'):
        p.add_argument(name, type=Path)
    a = p.parse_args(); source = a.source.resolve()
    replay = json.loads(a.replay_receipt.read_text())
    audit = json.loads(a.room_audit.read_text())
    if not audit['complete'] or not audit['all_static_nodes_accounted_for']:
        raise ValueError('Incomplete support audit')
    for name in ('scene.xml', 'g1_motion.npz', 'object_motion.npz'):
        path = source / name; actual = sha(path)
        for record in (replay, audit):
            hashes = record['input_sha256']
            if hashes.get(str(path.resolve()), hashes.get(str(path))) != actual:
                raise ValueError('Support audit and source differ')
    supports = {key: value for key, value in audit['worst_pairs'].items()
                if key.rsplit(' / ', 1)[-1] in ('floor', 'rubber_mat')
                and 'ankle' in value['body']}
    if not supports: raise ValueError('No measured foot-support penetration')
    lift = max(v['depth_m'] for v in supports.values()) + .0001
    if not 0 < lift <= .03:
        raise ValueError('Required translation exceeds this bounded small-placement proposal')
    model = mujoco.MjModel.from_xml_path(str(source / 'scene.xml')); data = mujoco.MjData(model)
    if model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE or model.jnt_qposadr[0] != 0:
        raise ValueError('Expected first joint to be the G1 free root')
    if model.body(int(model.jnt_bodyid[0])).name != 'pelvis':
        raise ValueError('Unexpected free-root body')
    with np.load(source / 'g1_motion.npz') as archive:
        values = {k: archive[k].copy() for k in archive.files}
    qpos = values['qpos']
    arms = [j for j in range(model.njnt)
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
            and any(word in (model.joint(j).name or '') for word in ('shoulder', 'elbow', 'wrist', '_hand_'))]
    if not arms: raise ValueError('No articulated arms')
    feet = [model.body(name).id for name in ('left_ankle_roll_link', 'right_ankle_roll_link')]
    tested_frames = sorted({int(v['frame']) for v in supports.values()})
    trials = []
    for frame in tested_frames:
        data.qpos[:] = qpos[frame]; mujoco.mj_kinematics(model, data)
        before_pos = data.xpos[feet].copy(); before_rot = data.xmat[feet].copy()
        for j in arms:
            col = model.jnt_qposadr[j]; data.qpos[col] += .05 if j % 2 else -.05
            if model.jnt_limited[j]: data.qpos[col] = np.clip(data.qpos[col], *model.jnt_range[j])
        mujoco.mj_kinematics(model, data)
        position_change = float(np.linalg.norm(data.xpos[feet] - before_pos, axis=1).max())
        rotation_change = float(np.abs(data.xmat[feet] - before_rot).max())
        if max(position_change, rotation_change) > 1e-10:
            raise ValueError('Arm-only trial unexpectedly affects the support geometry')
        trials.append(dict(frame=frame, foot_displacement_m=position_change,
                           foot_rotation_matrix_change=rotation_change))
    rotation = np.asarray(replay['rigid_transform']['rotation'])
    room_delta = np.array([0., 0., lift]); original_delta = rotation.T @ room_delta
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=0):
        raise ValueError('Nonrigid registration')
    proposed = qpos.copy(); proposed[:, :3] += original_delta
    if not np.array_equal(proposed[:, 3:], qpos[:, 3:]):
        raise ValueError('Joint or root orientation changed')
    actual_delta = (proposed[:, :3] - qpos[:, :3]) @ rotation.T
    if not np.allclose(actual_delta, room_delta, atol=1e-6, rtol=0):
        raise ValueError('Nonuniform root displacement')
    values['qpos'] = proposed
    values['root_translation'] = proposed[:, :3].copy()
    values['root_quaternion_wxyz'] = proposed[:, 3:7].copy()
    values['joint_positions'] = proposed[:, 7:].copy()
    objects = np.load(source / 'object_motion.npz')
    object_body = model.body('demo_object').id
    mocap = int(model.body_mocapid[object_body])
    if mocap < 0 or len(objects['position']) != len(proposed):
        raise ValueError('Unsupported object track for body-cache reconstruction')
    body_positions = []
    for frame, pose in enumerate(proposed):
        data.qpos[:] = pose
        data.mocap_pos[mocap] = objects['position'][frame]
        data.mocap_quat[mocap] = objects['quaternion_wxyz'][frame]
        mujoco.mj_kinematics(model, data)
        body_positions.append(data.xpos.copy())
    values['body_positions'] = np.asarray(body_positions)
    values['body_names'] = np.asarray([model.body(i).name or 'world' for i in range(model.nbody)])
    inherited_diagnostics = []
    for key in ('foot_contact', 'orientation_errors_radians', 'fit_errors_m'):
        if key in values:
            if 'inherited_' + key in values:
                raise ValueError('Ambiguous inherited diagnostic history')
            values['inherited_' + key] = values.pop(key)
            inherited_diagnostics.append(key)
    a.destination.mkdir(parents=True, exist_ok=False)
    # Link input-only assets. Never link an audit output that a later check writes.
    linked = []
    for name in ('scene.xml', 'object_motion.npz', 'human_parameters.npz',
                 'retarget_receipt.json', 'source_start.png'):
        path = source / name
        if path.exists():
            (a.destination / name).symlink_to(path); linked.append(name)
    np.savez(a.destination / 'g1_motion.npz', **values)
    mujoco.MjModel.from_xml_path(str(a.destination / 'scene.xml'))
    report = dict(candidate_only=True, accepted=False, source=str(source),
                  frames=len(proposed), linked_inputs=linked,
                  root_translation_room_world_m=room_delta.tolist(),
                  root_translation_original_world_m=original_delta.tolist(),
                  root_orientation_and_joints_unchanged=True, object_track_unchanged=True,
                  root_joint_aliases_synchronized=True, body_positions_recomputed=True,
                  inherited_diagnostics_renamed=inherited_diagnostics,
                  inherited_diagnostic_scope='Historical values retained with inherited_ prefix; not current candidate validation',
                  scene_parameters_unchanged=True, trajectory_offset_constant=True,
                  arm_only_test=dict(perturbation_rad=.05, joint_names=[model.joint(j).name for j in arms], trials=trials,
                                     scope='Kinematic trial with root/legs fixed, not an optimization or physics execution'),
                  support_measurements=supports,
                  input_sha256={str(path): sha(path) for path in (source / 'g1_motion.npz', source / 'object_motion.npz',
                                                               source / 'scene.xml', a.replay_receipt, a.room_audit)},
                  output_motion_sha256=sha(a.destination / 'g1_motion.npz'),
                  validation_pending=['Whole-room, self and object collisions', 'Foot support and hand-object gap changes',
                                      'Source-image alignment and continuity', 'Complete parent/candidate three-panel videos',
                                      'User behavior review'],
                  limitations=['This proposed placement targets support penetration only.',
                               'Bottle/table intersections are deliberately not concealed by moving the object.',
                               'A clearance margin does not prove foot contact forces or dynamic stability.'])
    (a.destination / 'root_clearance_receipt.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(candidate_only=True, root_translation_room_world_m=room_delta.tolist(),
                         arm_trial_frames=tested_frames, accepted=False)), flush=True)


if __name__ == '__main__':
    main()
