"""Jointly diagnose placement and a fixed grasp direction with source-consistent waist heading.

Does not modify or accept any trajectory. Root placement may translate by12cm; legs, idle arm, object,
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
    for name in ('source', 'anchor', 'registration', 'destination'):
        p.add_argument(name, type=Path)
    p.add_argument('--grip-orbit-deg', type=float, default=0.,
                   help='One constant grip rotation around the fitted bottle axis for every tested frame')
    a = p.parse_args()
    paths = [a.source / s for s in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    paths += [a.anchor / 'exact_grip_pose.npz', a.registration, Path(__file__)]
    hashes = {str(x.resolve()): hashlib.sha256(x.read_bytes()).hexdigest() for x in paths}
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
    d.qpos[:] = aq; d.mocap_pos[mc] = obj['position'][af]; d.mocap_quat[mc] = obj['quaternion_wxyz'][af]; kin(m, d)
    relative_p = d.xmat[oid].reshape(3, 3).T @ (d.xpos[wrist] - d.xpos[oid])
    relative_r = d.xmat[oid].reshape(3, 3).T @ d.xmat[wrist].reshape(3, 3)
    # Probe the other palm-up/down orientation around the bottle, retaining
    # the original finger closure. This is only a rigid grasp hypothesis;
    # collision and independent gravity support must still pass.
    object_rotation=d.xmat[oid].reshape(3,3).copy()
    contact_points=[object_rotation.T@(c.pos-d.xpos[oid]) for c in d.contact
                    if oid in m.geom_bodyid[[c.geom1,c.geom2]]
                    and any('right_hand_' in m.body(int(m.geom_bodyid[g])).name for g in (c.geom1,c.geom2))]
    if len(contact_points)<2:raise ValueError('Cannot infer grasp-height pivot without contact evidence')

    bottle = [g for g in range(m.ngeom) if m.geom(g).name.startswith('fitted_bottle_frustum_')]
    assert len(bottle) > 8
    centers = m.geom_pos[bottle]; center = centers.mean(axis=0)
    _, singular, vectors = np.linalg.svd(centers-center, full_matrices=False)
    assert singular[1]/singular[0] < .01
    axial=vectors[0]
    pivot=center+axial*float((np.mean(contact_points,axis=0)-center)@axial)
    radial=relative_p-pivot;radial-=axial*float(radial@axial)
    if np.linalg.norm(radial)<1e-4:raise ValueError('Undefined grasp radial axis')
    radial/=np.linalg.norm(radial)
    flip=Rotation.from_rotvec(np.pi*radial).as_matrix()
    relative_p=pivot+flip@(relative_p-pivot);relative_r=flip@relative_r

    orbit = Rotation.from_rotvec(vectors[0]*np.radians(a.grip_orbit_deg)).as_matrix()
    relative_p = center + orbit @ (relative_p-center)
    relative_r = orbit @ relative_r
    plane = rr.T[:, :2]
    lower = np.r_[[-.12, -.12], m.jnt_range[arm, 0], -np.pi]
    upper = np.r_[[.12, .12], m.jnt_range[arm, 1], np.pi]
    yaw_index = 2 + arm.index(m.joint('waist_yaw_joint').id)
    lower[yaw_index] = -np.radians(20); upper[yaw_index] = np.radians(20)
    mutable = {m.body('pelvis').id}
    controllable = lambda pair: any(belongs(m, int(m.geom_bodyid[g]), b) for g in pair for b in mutable)
    results = []; poses = []
    for frame in (len(motion)-1,):
        fixed = motion[frame].copy(); fixed[fa] = aq[fa]
        d.mocap_pos[mc] = obj['position'][frame]; d.mocap_quat[mc] = obj['quaternion_wxyz'][frame]
        rot = Rotation.from_quat(obj['quaternion_wxyz'][frame][[1, 2, 3, 0]]).as_matrix()
        target = obj['position'][frame] + rot @ relative_p; orient = rot @ relative_r
        def residual(x):
            d.qpos[:] = fixed; d.qpos[:3] += plane @ x[:2]; d.qpos[adr] = x[2:-1]; kin(m, d)
            turn = Rotation.from_rotvec(vectors[0]*x[-1]).as_matrix()
            target = obj['position'][frame] + rot @ (center + turn @ (relative_p-center))
            orient = rot @ turn @ relative_r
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
        direction = plane.T @ (obj['position'][0]-motion[0,:3]); direction /= np.linalg.norm(direction)
        for seed_name, seed in [('side_minus90', np.r_[[0.,0.], fixed[adr], -np.pi/2]), ('side_plus90', np.r_[[0.,0.], fixed[adr], np.pi/2]), ('backward', np.r_[-.10*direction, aq[adr], 0.]), ('opposite', np.r_[[0.,0.], aq[adr], np.pi-1e-6])]:
            warm = least_squares(residual, np.clip(seed, lower+1e-8, upper-1e-8),
                                 bounds=(lower, upper), max_nfev=200)
            x = warm.x; known = {pair for pair in gaps(x) if controllable(pair)}
            for iteration in range(4):
                pairs = sorted(known)
                def clearance(x):
                    current = gaps(x)
                    return np.array([current.get(pair, .002) - (0 if oid in m.geom_bodyid[list(pair)] or any('ankle' in m.body(int(m.geom_bodyid[g])).name for g in pair) else .00002) for pair in pairs])*1000
                constraints = [dict(type='eq', fun=residual), dict(type='ineq', fun=lambda x: tilt(x)-np.cos(np.radians(10))), dict(type='ineq', fun=lambda x:.12**2-float(x[:2]@x[:2]))]
                if pairs: constraints.append(dict(type='ineq', fun=clearance))
                fit = minimize(lambda x: 1000*float(x[:2]@x[:2])+.5*float((x[2:-1]-seed[2:-1])@(x[2:-1]-seed[2:-1]))+20*x[yaw_index]**2+10*(1-tilt(x)), x,
                               method='SLSQP', bounds=list(zip(lower, upper)), constraints=constraints,
                               options=dict(maxiter=160, ftol=1e-11, eps=1e-6))
                x = fit.x; contacts = gaps(x); error = residual(x)
                worst = sorted(contacts.items(), key=lambda item: item[1])[:8]
                depth = max([0.] + [-v for v in contacts.values()]); angle = float(np.degrees(np.arccos(np.clip(tilt(x), -1, 1))))
                passed = np.linalg.norm(x[:2]) <= .1200001 and depth <= 1e-8 and np.linalg.norm(error[:3]) <= .01 and np.linalg.norm(error[3:]) <= .01 and angle <= 10.000001
                if passed: break
                known.update(pair for pair in contacts if controllable(pair))
            row = dict(frame=frame, seed=seed_name, grip_orbit_delta_deg=float(np.degrees(x[-1])+a.grip_orbit_deg), waist_yaw_deg=float(np.degrees(x[yaw_index])), root_delta_m=(plane@x[:2]).tolist(), root_delta_norm_m=float(np.linalg.norm(x[:2])), endpoint_checks_pass=bool(passed), solver_success=bool(fit.success),
                       penetration_m=depth, torso_tilt_deg=angle, wrist_error_m=float(np.linalg.norm(error[:3])/1000),
                       wrist_rotation_error_rad=float(np.linalg.norm(error[3:])/100),
                       worst_pairs=[dict(geoms=[m.geom(g).name for g in pair], gap_m=v) for pair, v in worst])
            results.append(row); poses.append(d.qpos.copy()); print(json.dumps(row), flush=True)
    for path, digest in hashes.items(): assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    a.destination.mkdir(parents=True, exist_ok=False)
    np.savez(a.destination/'diagnostic_poses.npz', qpos=np.asarray(poses), frames=[r['frame'] for r in results])
    (a.destination/'reachability.json').write_text(json.dumps(dict(input_sha256=hashes, results=results,
        grasp_radial_flip_deg=180, grasp_flip_pivot=pivot.tolist(), grasp_flip_axis=radial.tolist(), grip_orbit_delta_deg=a.grip_orbit_deg, bottle_axis=vectors[0].tolist(), bottle_axis_point=center.tolist(),
        placement_limit_m=.12, waist_yaw_limit_deg=20, fixed_grip_orbit_is_optimized=True, placement_basis=plane.tolist(), trajectory_modified=False, accepted=False, scope='Native geometry endpoint diagnostics only; no room, temporal, force, or visual certificate'), indent=2))


if __name__ == '__main__': main()
