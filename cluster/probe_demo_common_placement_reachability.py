"""Test one checked constant placement at multiple contact frames.

Does not modify or accept any trajectory. Fixed root, legs, idle arm, object,
and checked object-relative grasp are preserved. Full-room and temporal checks
remain separate; a successful endpoint is not a valid motion.
"""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation
from demo_box_separation import stable_contacts
from fit_demo_dreamcontrol_hands import kin, belongs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'anchor', 'registration', 'placement', 'destination'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    paths = [a.source / s for s in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    paths += [a.anchor / 'exact_grip_pose.npz', a.registration, Path(__file__), a.placement/'selected_pose.json', a.placement/'selected_pose.npz']
    hashes = {str(x.resolve()): hashlib.sha256(x.read_bytes()).hexdigest() for x in paths}
    placement = json.loads((a.placement/'selected_pose.json').read_text())
    assert placement['complete'] and placement['static_gravity_feasible'] and placement['source_maximum_penetration_m'] <= 1e-8
    for path in paths[:3]: assert placement['input_sha256'][str(path.resolve())] == hashes[str(path.resolve())]
    assert placement['output_pose_sha256'] == hashes[str((a.placement/'selected_pose.npz').resolve())]
    delta = np.asarray(placement['selected']['root_delta_m'])
    placed_q = np.load(a.placement/'selected_pose.npz')['qpos']
    m = mujoco.MjModel.from_xml_path(str(paths[0])); d = mujoco.MjData(m)
    m.opt.disableflags = 0; m.opt.ccd_tolerance = 1e-10; m.opt.ccd_iterations = 200
    m.geom_margin[:] = np.maximum(m.geom_margin, .002)
    m.pair_margin[:] = np.maximum(m.pair_margin, .002)
    motion = np.load(paths[1])['qpos']; obj = np.load(paths[2]); saved = np.load(paths[3])
    aq = saved['qpos']; af = int(saved['source_frame'])
    rr = np.asarray(json.loads(a.registration.read_text())['rigid_transform']['rotation'])
    oid = m.body('demo_object').id; mc = m.body_mocapid[oid]
    wrist = m.body('right_wrist_yaw_link').id; torso = m.body('torso_link').id
    arm = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
           and m.joint(j).name.startswith(('waist_', 'right_shoulder_', 'right_elbow_', 'right_wrist_'))]
    fingers = [j for j in range(m.njnt) if m.joint(j).name.startswith('right_hand_')]
    adr = m.jnt_qposadr[arm]; fa = m.jnt_qposadr[fingers]
    lower = m.jnt_range[arm, 0].copy(); upper = m.jnt_range[arm, 1].copy()
    yaw_index = arm.index(m.joint('waist_yaw_joint').id)
    lower[yaw_index] = -np.radians(20); upper[yaw_index] = np.radians(20)
    selected_frame = int(placement['selected']['frame'])
    d.qpos[:] = placed_q; d.mocap_pos[mc] = obj['position'][selected_frame]; d.mocap_quat[mc] = obj['quaternion_wxyz'][selected_frame]; kin(m, d)
    relative_p = d.xmat[oid].reshape(3, 3).T @ (d.xpos[wrist] - d.xpos[oid])
    relative_r = d.xmat[oid].reshape(3, 3).T @ d.xmat[wrist].reshape(3, 3)
    bottle = [g for g in range(m.ngeom) if m.geom(g).name.startswith('fitted_bottle_frustum_')]
    assert len(bottle) > 8
    centers = m.geom_pos[bottle]; center = centers.mean(axis=0)
    _, singular, vectors = np.linalg.svd(centers-center, full_matrices=False)
    assert singular[1]/singular[0] < .01
    mutable = {int(m.jnt_bodyid[j]) for j in arm}
    controllable = lambda pair: any(belongs(m, int(m.geom_bodyid[g]), b) for g in pair for b in mutable)
    results = []; poses = []
    for frame in (120, 160, 170, 190, len(motion)-1):
        fixed = motion[frame].copy(); fixed[fa] = placed_q[fa]; fixed[:3] += delta
        d.mocap_pos[mc] = obj['position'][frame]; d.mocap_quat[mc] = obj['quaternion_wxyz'][frame]
        rot = Rotation.from_quat(obj['quaternion_wxyz'][frame][[1, 2, 3, 0]]).as_matrix()
        target = obj['position'][frame] + rot @ relative_p; orient = rot @ relative_r
        def residual(x):
            d.qpos[:] = fixed; d.qpos[adr] = x; kin(m, d)
            return np.r_[(d.xpos[wrist]-target)*1000,
                         Rotation.from_matrix(d.xmat[wrist].reshape(3, 3) @ orient.T).as_rotvec()*100]
        def gaps(x):
            residual(x); out = {}
            for c in stable_contacts(m, d):
                pair = tuple(sorted((int(c.geom1), int(c.geom2))))
                out[pair] = min(out.get(pair, np.inf), float(c.dist))
            return out
        def tilt(x):
            residual(x)
            return float((rr @ d.xmat[torso].reshape(3, 3)[:, 2])[2])
        for seed_name, seed in [('placed_endpoint', placed_q[adr]), ('sequential', fixed[adr]), ('checked_anchor', aq[adr])]:
            warm = least_squares(residual, np.clip(seed, lower+1e-8, upper-1e-8),
                                 bounds=(lower, upper), max_nfev=200)
            x = warm.x; known = {pair for pair in gaps(x) if controllable(pair)}
            for iteration in range(4):
                pairs = sorted(known)
                def clearance(x):
                    current = gaps(x)
                    return np.array([current.get(pair, .002) - (0 if oid in m.geom_bodyid[list(pair)] else .00002) for pair in pairs])*1000
                constraints = [dict(type='eq', fun=residual), dict(type='ineq', fun=lambda x: tilt(x)-np.cos(np.radians(10)))]
                if pairs: constraints.append(dict(type='ineq', fun=clearance))
                fit = minimize(lambda x: .5*float((x-seed)@(x-seed))+10*(1-tilt(x)), x,
                               method='SLSQP', bounds=list(zip(lower, upper)), constraints=constraints,
                               options=dict(maxiter=160, ftol=1e-11, eps=1e-6))
                x = fit.x; contacts = gaps(x); error = residual(x)
                worst = sorted(contacts.items(), key=lambda item: item[1])[:8]
                depth = max([0.] + [-v for v in contacts.values()]); angle = float(np.degrees(np.arccos(np.clip(tilt(x), -1, 1))))
                passed = depth <= 1e-8 and np.linalg.norm(error[:3]) <= .01 and np.linalg.norm(error[3:]) <= .01 and angle <= 10.000001
                if passed: break
                known.update(pair for pair in contacts if controllable(pair))
            row = dict(frame=frame, seed=seed_name, waist_yaw_deg=float(np.degrees(x[yaw_index])), endpoint_checks_pass=bool(passed), solver_success=bool(fit.success),
                       penetration_m=depth, torso_tilt_deg=angle, wrist_error_m=float(np.linalg.norm(error[:3])/1000),
                       wrist_rotation_error_rad=float(np.linalg.norm(error[3:])/100),
                       worst_pairs=[dict(geoms=[m.geom(g).name for g in pair], gap_m=v) for pair, v in worst])
            results.append(row); poses.append(d.qpos.copy()); print(json.dumps(row), flush=True)
            if passed: break
    for path, digest in hashes.items(): assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    a.destination.mkdir(parents=True, exist_ok=False)
    np.savez(a.destination/'diagnostic_poses.npz', qpos=np.asarray(poses), frames=[r['frame'] for r in results])
    (a.destination/'reachability.json').write_text(json.dumps(dict(input_sha256=hashes, results=results,
        waist_yaw_limit_deg=20, grasp_relative_pose_source='Selected independently checked pose',
        grip_orbit_delta_deg=placement['selected'].get('grip_orbit_delta_deg',0), bottle_axis=vectors[0].tolist(), bottle_axis_point=center.tolist(),
        constant_root_delta_m=delta.tolist(), trajectory_modified=False, accepted=False, scope='Native geometry endpoint diagnostics only; no room, temporal, force, or visual certificate'), indent=2))


if __name__ == '__main__': main()
