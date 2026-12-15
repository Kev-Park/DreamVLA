"""Repair an audited arm/hand contact interval without changing scene or root.

Candidate only: full independent collision/room/video evidence is required.
All time samples use the same objective; no task-phase objectives are used.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import minimize, LinearConstraint
from scipy.spatial.transform import Rotation
from demo_box_separation import stable_contacts
from fit_demo_dreamcontrol_hands import kin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'audit', 'destination'):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    evidence = json.loads(a.audit.read_text())
    bad = [float(v['frame']) + float(v.get('fraction', 0))
           for v in evidence['worst_pairs'].values() if v['depth_m'] > .001]
    if not bad:
        raise ValueError('No independently audited penetration above 1 mm')
    paths = [a.source/n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]+[a.audit]
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    m = mujoco.MjModel.from_xml_path(str(paths[0]))
    m.opt.disableflags = 0
    # Tighten collision-query convergence without changing shapes or filters.
    # Default mesh-contact precision is too coarse for derivative checks.
    m.opt.ccd_tolerance = 1e-10
    m.opt.ccd_iterations = 200
    # Detect contacts before the positive clearance penalty becomes active.
    # Otherwise a zero detection margin introduces a discontinuous cost at touch.
    m.geom_margin[:] = np.maximum(m.geom_margin, .0002)
    m.pair_margin[:] = np.maximum(m.pair_margin, .0002)
    d = mujoco.MjData(m)
    values = dict(np.load(paths[1])); original = values['qpos']
    objects = np.load(paths[2]); oid = m.body('demo_object').id
    mc = int(m.body_mocapid[oid]); assert mc >= 0
    first = max(1, int(np.floor(min(bad)))-8)
    last = min(len(original)-2, int(np.ceil(max(bad)))+8)
    prefixes = ('right_shoulder_', 'right_elbow_', 'right_wrist_', 'right_hand_')
    joints = [j for j in range(m.njnt) if m.joint(j).name.startswith(prefixes)
              and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    assert len(joints) == 14
    adr = m.jnt_qposadr[joints]; dofs = m.jnt_dofadr[joints]
    wrist = m.body('right_wrist_yaw_link').id
    width = len(joints); n = last-first+1
    baseline = original[:, adr].copy()
    samples = []; velocity = np.zeros(m.nv)
    for frame in range(first-1, last+1):
        for fraction in (0., .25, .5, .75):
            q = original[frame].copy()
            mujoco.mj_differentiatePos(m, velocity, 1., original[frame], original[frame+1])
            mujoco.mj_integratePos(m, q, velocity, fraction)
            pos = (1-fraction)*objects['position'][frame]+fraction*objects['position'][frame+1]
            qa = objects['quaternion_wxyz'][frame]; qb = objects['quaternion_wxyz'][frame+1]
            qb = qb if qa@qb >= 0 else -qb
            quat = (1-fraction)*qa+fraction*qb; quat /= np.linalg.norm(quat)
            d.qpos[:] = q; d.mocap_pos[mc] = pos; d.mocap_quat[mc] = quat; kin(m, d)
            samples.append((frame, fraction, q, pos, quat, d.xpos[wrist].copy(), d.xmat[wrist].reshape(3, 3).copy()))
    a.destination.mkdir(parents=True, exist_ok=False)
    started = time.time(); calls = 0
    j1 = np.zeros((3, m.nv)); j2 = j1.copy(); jr = j1.copy()
    def objective(flat):
        nonlocal calls
        x = flat.reshape(n, width); all_joints = baseline.copy(); all_joints[first:last+1] = x
        delta = x-baseline[first:last+1]
        cost = float(np.sum(delta*delta)); grad = 2*delta
        local = all_joints[first-1:last+2]
        dg = np.zeros_like(local)
        for order, weight in ((1, 2.), (2, 20.)):
            diff = np.diff(local, n=order, axis=0); cost += weight*float(np.sum(diff*diff))
            g = 2*weight*diff
            if order == 1:
                dg[:-1] -= g; dg[1:] += g
            else:
                dg[:-2] += g; dg[1:-1] -= 2*g; dg[2:] += g
        grad += dg[1:-1]
        worst = 0.; wrist_error = 0.
        for frame, fraction, q, pos, quat, target, rotation in samples:
            d.qpos[:] = q
            d.qpos[adr] = (1-fraction)*all_joints[frame]+fraction*all_joints[frame+1]
            d.mocap_pos[mc] = pos; d.mocap_quat[mc] = quat; kin(m, d)
            local_gradient = np.zeros(width)
            error = d.xpos[wrist]-target; wrist_error = max(wrist_error, float(np.linalg.norm(error)))
            mujoco.mj_jacBody(m, d, j1, jr, wrist)
            cost += 1e4*float(error@error); local_gradient += 2e4*(error@j1[:, dofs])
            rot = Rotation.from_matrix(d.xmat[wrist].reshape(3, 3)@rotation.T).as_rotvec()
            cost += 100*float(rot@rot); local_gradient += 200*(rot@jr[:, dofs])
            # A manifold can change its number of points under tiny perturbations.
            # Score each geometry pair once, using its deepest active contact.
            pairs = {}
            for contact in stable_contacts(m, d):
                key = tuple(sorted((int(contact.geom1), int(contact.geom2))))
                if key not in pairs or contact.dist < pairs[key].dist:
                    pairs[key] = contact
            for contact in pairs.values():
                gap = .0001-float(contact.dist)
                if gap <= 0:
                    continue
                b1, b2 = map(int, m.geom_bodyid[[contact.geom1, contact.geom2]])
                normal = np.asarray(contact.frame[:3])
                p1 = getattr(contact, 'point1', contact.pos-normal*float(contact.dist)/2)
                p2 = getattr(contact, 'point2', contact.pos+normal*float(contact.dist)/2)
                mujoco.mj_jac(m, d, j1, None, p1, b1); mujoco.mj_jac(m, d, j2, None, p2, b2)
                derivative = normal@(j2-j1)[:, dofs]
                cost += 1e8*gap*gap; local_gradient -= 2e8*gap*derivative
                worst = max(worst, -float(contact.dist))
            for f, weight in ((frame, 1-fraction), (frame+1, fraction)):
                if first <= f <= last:
                    grad[f-first] += weight*local_gradient
        calls += 1
        if calls % 25 == 0:
            progress = dict(complete=False, calls=calls, elapsed_seconds=time.time()-started,
                            cost=cost, max_mutable_contact_penetration_m=worst,
                            max_wrist_position_deviation_m=wrist_error)
            (a.destination/'progress.json').write_text(json.dumps(progress, indent=2))
            print(json.dumps(progress), flush=True)
        return cost, grad.ravel()
    fps = float(values['fps']); assert fps > 0
    speed_bound = np.deg2rad(90.)
    step_bound = speed_bound/fps
    # Use a smooth, joint-bounded initialization instead of retaining the
    # penetrating one-frame arm jump. Root and object timing remain unchanged.
    initial = np.linspace(baseline[first-1], baseline[last+1], n+2)[1:-1].ravel()
    if np.max(abs(baseline[last+1]-baseline[first-1]))/(n+1) > step_bound:
        raise ValueError('Audited interval too short for the requested continuity bound')
    basis = np.vstack([np.zeros((1,n)), np.eye(n), np.zeros((1,n))])
    difference = np.kron(np.diff(basis, axis=0), np.eye(width))
    endpoints = np.zeros((n+2,width)); endpoints[0] = baseline[first-1]; endpoints[-1] = baseline[last+1]
    offset = np.diff(endpoints, axis=0).ravel()
    continuity = LinearConstraint(difference, -step_bound-offset, step_bound-offset)
    assert np.max(abs(difference@initial+offset)) <= step_bound+1e-12
    bounds = [tuple(m.jnt_range[j]) for _ in range(n) for j in joints]
    # Validate analytic derivatives against the unchanged actual contact scene.
    direction = np.sin(np.arange(len(initial))+.37); direction /= np.linalg.norm(direction)
    epsilon = 1e-6; value, gradient = objective(initial)
    values_by_step = []
    for epsilon in (1e-4, 1e-5, 1e-6):
        plus = objective(initial+epsilon*direction)[0]
        minus = objective(initial-epsilon*direction)[0]
        values_by_step.append(dict(epsilon=epsilon, plus=plus, minus=minus, derivative=(plus-minus)/(2*epsilon)))
    numerical = values_by_step[-1]['derivative']
    analytic = float(gradient@direction)
    relative = abs(analytic-numerical)/max(1., abs(analytic), abs(numerical))
    (a.destination/'gradient_check.json').write_text(json.dumps(dict(base_cost=value, analytic=analytic, numerical=numerical, relative_error=relative, finite_differences=values_by_step), indent=2))
    if relative > .03:
        raise ValueError(f'Contact gradient check failed: {relative}')
    def scaled_objective(x):
        cost, gradient = objective(x)
        return cost*1e-4, gradient*1e-4
    result = minimize(scaled_objective, initial, jac=True, bounds=bounds, method='SLSQP',
                      constraints=[continuity], options=dict(maxiter=300, ftol=1e-9))
    actual_step = float(np.max(abs(difference@result.x+offset)))
    if actual_step > step_bound+1e-5:
        (a.destination/'failure.json').write_text(json.dumps(dict(reason='Continuity constraint failed', max_step_rad=actual_step, bound_rad=step_bound, solver_message=str(result.message)), indent=2))
        raise ValueError('Rejected infeasible optimizer output; no motion saved')
    candidate = original.copy(); candidate[first:last+1, adr] = result.x.reshape(n, width)
    unchanged = np.ones(m.nq, bool); unchanged[adr] = False
    assert np.array_equal(candidate[:, unchanged], original[:, unchanged])
    assert np.array_equal(candidate[:first], original[:first]) and np.array_equal(candidate[last+1:], original[last+1:])
    for p, digest in hashes.items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest
    for name in ('scene.xml', 'object_motion.npz', 'human_parameters.npz', 'scene_parameters.json', 'retarget_receipt.json', 'hand_model.json', 'manual_path_edits.json', 'environment', 'bottle_parameters.json'):
        p = a.source/name
        if p.exists():
            (a.destination/name).symlink_to(p.resolve(), target_is_directory=p.is_dir())
    values.update(qpos=candidate, root_translation=candidate[:, :3], root_quaternion_wxyz=candidate[:, 3:7], joint_positions=candidate[:, 7:])
    values.pop('body_positions', None)
    np.savez(a.destination/'g1_motion.npz', **values)
    receipt = dict(candidate_only=True, accepted=False, source=str(a.source.resolve()), input_sha256=hashes,
                   frame_range=[first, last], changed_joint_names=[m.joint(j).name for j in joints],
                   root_environment_object_other_joints_unchanged=True, gradient_relative_error=relative,
                   fit_collision_tolerance=float(m.opt.ccd_tolerance), fit_collision_iterations=int(m.opt.ccd_iterations),
                   fit_detection_margin_m=.0002, clearance_penalty_margin_m=.0001,
                   initialization='Linear joint interpolation between fixed surrounding frames',
                   fps=fps, fitting_speed_bound_deg_s=90., interval_max_joint_step_deg=float(np.degrees(actual_step)),
                   objective='Uniform subframe collision clearance, original wrist pose and joint continuity; local right arm/hand variables',
                   solver_success=bool(result.success), solver_message=str(result.message), iterations=int(result.nit),
                   elapsed_seconds=time.time()-started, calls=calls,
                   output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
                   pending=['Full source collision audit', 'Detailed room audit', 'Full synchronized comparison and semantic assessment', 'Grasp support'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(receipt, indent=2))
    print('COMPLETE', json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
