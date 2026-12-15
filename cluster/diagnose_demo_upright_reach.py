"""Diagnostic only: can waist/arms restore reference torso tilt at fixed root?

No trajectory is written or promoted. Separate collision and image checks are
needed before using any resulting posture in a reconstruction candidate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import kin
from demo_box_separation import stable_contacts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'reference', 'destination'):
        p.add_argument(name, type=Path)
    p.add_argument('--relax-idle-hand', action='store_true', help='Diagnostic: allow idle left hand to move while retaining the right wrist target.')
    a = p.parse_args()
    inputs = [a.source/n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    inputs += [a.reference/n for n in ('scene.xml', 'g1_motion.npz')]
    hashes = {str(x.resolve()): hashlib.sha256(x.read_bytes()).hexdigest() for x in inputs}
    m = mujoco.MjModel.from_xml_path(str(inputs[0])); m.opt.disableflags = 0; d = mujoco.MjData(m)
    rm = mujoco.MjModel.from_xml_path(str(inputs[3])); rd = mujoco.MjData(rm)
    q = np.load(inputs[1])['qpos']; ref = np.load(inputs[4])['qpos']; obj = np.load(inputs[2])
    assert len(q) == len(ref)
    prefixes = ('waist_', 'right_shoulder_', 'right_elbow_', 'right_wrist_', 'left_shoulder_', 'left_elbow_', 'left_wrist_')
    joints = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.joint(j).name.startswith(prefixes)]
    assert len(joints) == 17
    adr = m.jnt_qposadr[joints]; lower, upper = m.jnt_range[joints].T
    torso = m.body('torso_link').id; reference_torso = rm.body('torso_link').id
    wrists = [m.body(s+'_wrist_yaw_link').id for s in ('left', 'right')]
    mc = int(m.body_mocapid[m.body('demo_object').id]); rows = []
    for frame in sorted({0, len(q)//3, 2*len(q)//3, len(q)-1}):
        d.qpos[:] = q[frame]; d.mocap_pos[mc] = obj['position'][frame]; d.mocap_quat[mc] = obj['quaternion_wxyz'][frame]; kin(m, d)
        wrist_positions = d.xpos[wrists].copy(); wrist_rotations = d.xmat[wrists].reshape(2, 3, 3).copy()
        parent_rotation = d.xmat[torso].reshape(3, 3).copy()
        rd.qpos[:] = ref[frame]; mujoco.mj_kinematics(rm, rd)
        reference_rotation = rd.xmat[reference_torso].reshape(3, 3).copy()
        yaw = lambda r: np.arctan2(r[1, 0], r[0, 0])
        target = Rotation.from_euler('z', yaw(parent_rotation)-yaw(reference_rotation)).as_matrix()@reference_rotation
        initial = q[frame, adr].copy()
        def residual(x):
            d.qpos[:] = q[frame]; d.qpos[adr] = x; kin(m, d)
            positions = (d.xpos[wrists]-wrist_positions).ravel()
            rotations = np.concatenate([Rotation.from_matrix(d.xmat[w].reshape(3, 3)@wr.T).as_rotvec() for w, wr in zip(wrists, wrist_rotations)])
            body = Rotation.from_matrix(d.xmat[torso].reshape(3, 3)@target.T).as_rotvec()
            position_weights = np.repeat([20., 1000.], 3) if a.relax_idle_hand else 1000.
            rotation_weights = np.repeat([2., 100.], 3) if a.relax_idle_hand else 100.
            return np.r_[positions*position_weights, rotations*rotation_weights, body*(300 if a.relax_idle_hand else 100), (x-initial)*.1]
        result = least_squares(residual, np.clip(initial, lower+1e-10, upper-1e-10), bounds=(lower, upper), max_nfev=200)
        residual(result.x)
        contacts = sorted([c for c in stable_contacts(m, d) if c.dist < 0], key=lambda c:c.dist)
        tilt = lambda r: float(np.degrees(np.arccos(np.clip(r[2, 2], -1, 1))))
        rows.append(dict(frame=frame, solver_success=bool(result.success), evaluations=int(result.nfev),
                         parent_torso_tilt_deg=tilt(parent_rotation), reference_torso_tilt_deg=tilt(reference_rotation),
                         diagnostic_torso_tilt_deg=tilt(d.xmat[torso].reshape(3, 3)),
                         wrist_position_error_m=np.linalg.norm(d.xpos[wrists]-wrist_positions, axis=1).tolist(),
                         max_native_penetration_m=max([0.]+[-float(c.dist) for c in contacts]),
                         worst_pairs=[dict(pair=[m.geom(int(c.geom1)).name, m.geom(int(c.geom2)).name], penetration_m=-float(c.dist)) for c in contacts[:3]],
                         max_joint_change_deg=float(np.degrees(abs(result.x-initial).max()))))
    for name, digest in hashes.items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
    a.destination.parent.mkdir(parents=True, exist_ok=True)
    if a.destination.exists():
        raise FileExistsError(a.destination)
    report = dict(complete=True, diagnostic_only=True, motion_written=False, root_and_legs_fixed=True,
                  target='Reference torso orientation with current torso heading retained; current wrist poses preserved softly',
                  relaxed_idle_left_hand=a.relax_idle_hand,
                  input_sha256=hashes, frames=rows,
                  limitations=['Sparse pose reachability test, not a motion candidate.', 'Reference is earlier retargeting, not measured human orientation.', 'No detailed-room or dynamic support certificate.'])
    a.destination.write_text(json.dumps(report, indent=2)); print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
