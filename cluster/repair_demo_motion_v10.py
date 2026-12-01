"""Conservative v8-based recovery from the rejected v9 contact fit.

No image-derived forced contacts, action phases, or unconstrained projections.
Human parameters are restored verbatim. Robot/object corrections stay inside
a small trust region; smooth corrections are accepted only as whole trajectories.
This does not claim complete contact reconstruction or dynamic feasibility.
"""
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from refine_demo_scene_v4 import collision_model, contacts

ROOT = Path.home() / 'kevin/eval_videos'
OUT = ROOT / 'demo_reconstruction_v10'


def run(clip):
    source = ROOT / f'demo_reconstruction_v8/clip{clip:02d}'
    dest = OUT / source.name
    dest.mkdir(parents=True, exist_ok=False)
    for name in ['human_parameters.npz', 'g1_motion.npz', 'object_motion.npz',
                 'retarget_receipt.json', 'scene_parameters.json', 'scene.xml',
                 'g1_articulated.xml', 'scene_inventory.json']:
        shutil.copy2(source / name, dest / name)
    (dest / 'environment').symlink_to(source / 'environment', target_is_directory=True)
    motion = dict(np.load(dest / 'g1_motion.npz'))
    obj = dict(np.load(dest / 'object_motion.npz'))
    model = collision_model(dest)
    data = mujoco.MjData(model)
    initial = motion['qpos'].copy()
    positions = obj['position'].copy()
    object_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'demo_object')
    orient_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in
                  ['pelvis', 'torso_link', 'left_ankle_roll_link', 'right_ankle_roll_link']]
    # Root translation <= 1 cm, root rotation <= 2 degrees/component,
    # each hinge <= 5 degrees; object translation <= 3 cm/component.
    limits = np.r_[np.full(3, .01), np.full(3, np.deg2rad(2)),
                   np.full(model.nv - 6, np.deg2rad(5)), np.full(3, .03)]
    corrections = np.zeros((len(initial), model.nv + 3))

    def set_frame(frame, correction):
        data.qpos[:] = initial[frame]
        mujoco.mj_integratePos(model, data.qpos, correction[:model.nv], 1)
        data.mocap_pos[0] = positions[frame] + correction[-3:]
        data.mocap_quat[0] = obj['quaternion_wxyz'][frame]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)

    for frame in range(len(initial)):
        set_frame(frame, corrections[frame])
        desired = data.xmat[orient_ids].reshape(-1, 3, 3).copy()
        for _ in range(12):
            set_frame(frame, corrections[frame])
            rows, rhs = [], []
            for c in contacts(model, data):
                a = np.zeros((3, model.nv)); b = a.copy()
                bi, bj = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
                mujoco.mj_jac(model, data, a, None, c.pos, bi)
                mujoco.mj_jac(model, data, b, None, c.pos, bj)
                normal = np.array(c.frame[:3])
                rows.append(np.r_[normal @ (b-a), normal * ((bj == object_id)-(bi == object_id))] * 5)
                rhs.append((.0002-c.dist)*5)
            for bi, target in zip(orient_ids, desired):
                jac = np.zeros((3, model.nv))
                mujoco.mj_jacBody(model, data, None, jac, bi)
                rows.extend(np.c_[jac, np.zeros((3, 3))] * 2)
                rhs.extend(Rotation.from_matrix(target @ data.xmat[bi].reshape(3, 3).T).as_rotvec() * 2)
            J = np.asarray(rows); r = np.asarray(rhs)
            regular = np.diag(np.r_[np.full(model.nv, .5), np.full(3, .1)])
            delta = np.linalg.solve(J.T @ J + regular, J.T @ r - regular @ corrections[frame])
            corrections[frame] = np.clip(corrections[frame] + delta, -limits, limits)
        if frame % 60 == 0:
            print('FIT', clip, frame, flush=True)
    # Smooth the correction, not the observed motion, and bound additional speed.
    corrections = gaussian_filter1d(corrections, 3, axis=0)
    speed_limits = np.r_[np.full(3, .001), np.full(model.nv-3, .01), np.full(3, .002)]
    corrections *= min(1., float(np.min(speed_limits / np.maximum(np.max(np.abs(np.diff(corrections, axis=0)), axis=0), 1e-12))))

    def measure(correction):
        qs, bodies, depths, orientation = [], [], [], []
        for frame in range(len(initial)):
            set_frame(frame, np.zeros(model.nv+3))
            baseline_orientation = data.xmat[orient_ids].reshape(-1, 3, 3).copy()
            set_frame(frame, correction[frame])
            found = contacts(model, data)
            qs.append(data.qpos.copy()); bodies.append(data.xpos.copy())
            depths.append(max([-c.dist for c in found], default=0.))
            orientation.append(max(np.linalg.norm(Rotation.from_matrix(a @ b.T).as_rotvec()) for a,b in
                                   zip(baseline_orientation, data.xmat[orient_ids].reshape(-1,3,3))))
        return np.asarray(qs), np.asarray(bodies), np.asarray(depths), max(orientation)

    baseline = measure(np.zeros_like(corrections))
    chosen = baseline; accepted = 0.
    # Whole-sequence acceptance avoids per-frame switches/discontinuities.
    for factor in [1., .5, .25]:
        candidate = measure(corrections * factor)
        q, _, depths, orientation = candidate
        limits_ok = all(np.all((q[:, model.jnt_qposadr[j]] >= model.jnt_range[j,0]-1e-6) &
                              (q[:, model.jnt_qposadr[j]] <= model.jnt_range[j,1]+1e-6))
                        for j in range(1,model.njnt) if model.jnt_limited[j])
        if (np.isfinite(q).all() and limits_ok and orientation <= np.deg2rad(3)
                and depths.max() <= baseline[2].max()+.0001
                and np.sum(depths**2) <= np.sum(baseline[2]**2)+1e-10
                and np.max(np.abs(np.diff(q[:,7:],axis=0))) <=
                    np.max(np.abs(np.diff(initial[:,7:],axis=0)))+.0101):
            chosen = candidate; accepted = factor; break
    q, bodies, depths, orientation = chosen
    motion.update(qpos=q, root_translation=q[:,:3], root_quaternion_wxyz=q[:,3:7],
                  joint_positions=q[:,7:], body_positions=bodies,
                  body_names=np.array([mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,i) or 'world' for i in range(model.nbody)]))
    for key in ['fit_errors_m', 'orientation_errors_radians']:
        motion.pop(key, None)  # Old diagnostics must not masquerade as new measurements.
    obj['position'] = positions + corrections[:,-3:] * accepted
    np.savez(dest/'g1_motion.npz', **motion)
    np.savez(dest/'object_motion.npz', **obj)
    report = dict(complete=True, clip=clip, source='v8', human_restored_verbatim=True,
                  accepted_correction_scale=accepted, frames=len(q), phase_objectives=False,
                  max_joint_change_from_v8_degrees=float(np.rad2deg(np.max(np.abs(q[:,7:]-initial[:,7:])))),
                  max_orientation_change_degrees=float(np.rad2deg(orientation)),
                  max_frame_joint_change_degrees=float(np.rad2deg(np.max(np.abs(np.diff(q[:,7:],axis=0))))),
                  baseline_max_frame_joint_change_degrees=float(np.rad2deg(np.max(np.abs(np.diff(initial[:,7:],axis=0))))),
                  baseline_max_penetration_mm=float(baseline[2].max()*1000), max_penetration_mm=float(depths.max()*1000),
                  remaining_penetrating_frames=int(np.count_nonzero(depths)),
                  limitations=['Human contacts retain v8 limitations', 'Conservative repair, not complete motion reconstruction',
                               'Sampled geometric checks do not establish dynamic feasibility', 'User visual review required'])
    (dest/'motion_repair.json').write_text(json.dumps(report,indent=2))
    meta=json.loads((dest/'retarget_receipt.json').read_text())
    for key in ['mean_fit_cm','p95_fit_cm','per_target_mean_cm','orientation_mean_error_degrees']:
        meta.pop(key,None)
    meta.update(method='v10 bounded, temporally smooth v8 correction; human restored to v8', limitations=report['limitations'])
    (dest/'retarget_receipt.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(report),flush=True)
    return report


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    reports = [run(c) for c in [1,3,5,2,4,6]]
    for name in ['shared_scene.json','material_provenance.json']:
        shutil.copy2(ROOT/'demo_reconstruction_v8'/name, OUT/name)
    (OUT/'motion_repair_summary.json').write_text(json.dumps(reports,indent=2))
    (OUT/'contact_controller.json').write_text(json.dumps(dict(complete=True,stage='bounded_repair_complete')))
