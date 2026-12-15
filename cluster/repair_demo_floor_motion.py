"""Fit a continuously speed-bounded waist/arm trajectory with cubic splines.

All upper-body joints including DreamControl fingers are editable.
Uniform objectives across time; no task-phase labels. Earlier retargeted torso
orientation is a posture prior, not ground-truth human orientation. Independent
full-video, collision, room and continuity evidence is required for promotion.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import minimize, LinearConstraint
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation
from demo_box_separation import stable_contacts
from fit_demo_dreamcontrol_hands import kin, belongs
from demo_fit_room_proxies import build as build_room
from demo_source_landmark_objective import SourceLandmarks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'reference', 'destination', 'alignment', 'room_glb', 'registration', 'support_audit', 'support_coordinates'):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    paths = [a.source/n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    paths += [a.reference/n for n in ('scene.xml', 'g1_motion.npz')]
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    m = mujoco.MjModel.from_xml_path(str(paths[0])); d = mujoco.MjData(m)
    m.opt.disableflags = 0; m.opt.ccd_tolerance = 1e-10; m.opt.ccd_iterations = 200
    m.geom_margin[:] = np.maximum(m.geom_margin, .001)
    m.pair_margin[:] = np.maximum(m.pair_margin, .001)
    rm = mujoco.MjModel.from_xml_path(str(paths[3])); rd = mujoco.MjData(rm)
    values = dict(np.load(paths[1])); original = values['qpos']
    reference = np.load(paths[4])['qpos']; objects = dict(np.load(paths[2]))
    assert len(original) == len(reference)
    mutable_names = [m.geom(g).name for g in range(m.ngeom) if belongs(m,int(m.geom_bodyid[g]),m.body('pelvis').id) and (m.geom_contype[g] or m.geom_conaffinity[g])]
    m, room = build_room(paths[0],a.room_glb,a.registration,original,mutable_names,native_contacts=True)
    d = mujoco.MjData(m)
    m.opt.disableflags=0; m.opt.ccd_tolerance=1e-10; m.opt.ccd_iterations=200
    m.geom_margin[:] = np.maximum(m.geom_margin,.001); m.pair_margin[:] = np.maximum(m.pair_margin,.001)
    support_report=json.loads((a.support_audit/'room_hull_audit.json').read_text())
    for input_path in paths[:3]:
        if support_report['input_sha256'][str(input_path.resolve())] != hashes[str(input_path.resolve())]:
            raise ValueError('Foot support evidence does not match original parent')
    support_rows=json.loads((a.support_audit/'foot_support_samples.json').read_text())
    initial_support=next(row for row in support_rows if row['frame']==0 and row['fraction']==0)
    registration=json.loads(a.registration.read_text())
    up=np.asarray(registration['rigid_transform']['rotation']).T@np.array([0.,0.,1.])
    coordinates=json.loads(a.support_coordinates.read_text())
    for path in paths[:3]:
        assert coordinates['input_sha256'][str(path.resolve())]==hashes[str(path.resolve())]
    hashes[str(a.support_coordinates.resolve())]=hashlib.sha256(a.support_coordinates.read_bytes()).hexdigest()
    object_rows=[row for row in coordinates['rows'] if row['frame']==0 and row['body']=='demo_object']
    gaps=[gap['vertical_gap_m'] for row in object_rows for gap in row['surface_gaps'].values() if gap['footprint_inside_surface_aabb']]
    if not gaps:raise ValueError('No supported initial object footprint')
    object_lift=.0001-min(gaps)
    if not 0<object_lift<.06:raise ValueError('Unexpected object support correction')
    object_delta=up*object_lift
    objects['position']=objects['position']+object_delta
    feet=[m.body(side+'_ankle_roll_link').id for side in ('left','right')]
    d.qpos[:]=original[0]; kin(m,d)
    foot_positions=d.xpos[feet].copy(); foot_rotations=d.xmat[feet].reshape(2,3,3).copy()
    support_shifts=[]
    for index,side in enumerate(('left','right')):
        shift=.0001-float(initial_support[side+'_minimum_gap_m'])
        if abs(shift)>.06: raise ValueError('Foot support adjustment exceeds independently diagnosed 6 cm bound')
        foot_positions[index]+=up*shift; support_shifts.append(shift)
    for extra in [a.room_glb,a.registration,a.support_audit/'room_hull_audit.json',a.support_audit/'foot_support_samples.json',Path(__file__).with_name('demo_fit_room_proxies.py')]:
        hashes[str(extra.resolve())]=hashlib.sha256(extra.read_bytes()).hexdigest()
    prefixes = ('waist_', 'right_shoulder_', 'right_elbow_', 'right_wrist_',
                'left_shoulder_', 'left_elbow_', 'left_wrist_', 'left_hand_', 'right_hand_', 'left_hip_', 'left_knee_', 'left_ankle_', 'right_hip_', 'right_knee_', 'right_ankle_')
    joints = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.joint(j).name.startswith(prefixes)]
    assert len(joints) == 43
    adr = m.jnt_qposadr[joints]; dofs = m.jnt_dofadr[joints]
    baseline = original[:, adr].copy(); n, width = baseline.shape
    landmarks = SourceLandmarks(m, a.alignment, a.source, n)
    # Include observed knees/ankles to discourage the excessive squat seen in
    # the source/candidate comparison; preserve the detector's confidence mask.
    landmark_report=json.loads(a.alignment.read_text())
    landmark_names=list(landmark_report['mapping'].values())
    landmarks.indices=list(range(len(landmark_names)))
    landmarks.bodies=[m.body(name).id for name in landmark_names]
    landmarks.weight=2.
    hashes.update(landmarks.input_sha256)
    idle_columns = [i for i,j in enumerate(joints) if m.joint(j).name.startswith(('left_shoulder_', 'left_elbow_', 'left_wrist_'))]
    idle_reference_addresses = [int(rm.jnt_qposadr[rm.joint(m.joint(joints[i]).name).id]) for i in idle_columns]
    idle_reference = reference[:, idle_reference_addresses]
    assert len(idle_columns) == 7
    finger_columns = [i for i,j in enumerate(joints) if '_hand_' in m.joint(j).name]
    assert len(finger_columns) == 14
    torso = m.body('torso_link').id; rt = rm.body('torso_link').id
    wrists = [m.body(s+'_wrist_yaw_link').id for s in ('left', 'right')]
    mc = int(m.body_mocapid[m.body('demo_object').id]); assert mc >= 0
    targets = []
    yaw = lambda r: np.arctan2(r[1, 0], r[0, 0])
    for frame in range(n):
        d.qpos[:] = original[frame]; kin(m, d)
        rd.qpos[:] = reference[frame]; mujoco.mj_kinematics(rm, rd)
        current = d.xmat[torso].reshape(3, 3); previous = rd.xmat[rt].reshape(3, 3)
        target = Rotation.from_euler('z', yaw(current)-yaw(previous)).as_matrix()@previous
        positions=d.xpos[wrists].copy();positions[1]+=object_delta
        targets.append((target, positions, d.xmat[wrists].reshape(2, 3, 3).copy()))
    a.destination.mkdir(parents=True, exist_ok=False)
    image_checks = landmarks.validate_gradient(m,d,original,adr,dofs)
    (a.destination/'image_gradient_check.json').write_text(json.dumps(image_checks,indent=2))
    jp = np.zeros((3, m.nv)); jr = jp.copy(); j2 = jp.copy()
    calls = 0; started = time.time()
    def objective(flat):
        nonlocal calls
        x = flat.reshape(n, width); delta = x-baseline
        cost = .1*float(np.sum(delta**2)); grad = .2*delta
        finger_error = delta[:, finger_columns]
        cost += 100.*float(np.sum(finger_error**2)); grad[:, finger_columns] += 200.*finger_error
        idle_error = x[:, idle_columns]-idle_reference
        cost += 100.*float(np.sum(idle_error**2)); grad[:, idle_columns] += 200.*idle_error
        for order, weight in ((1, 20.), (2, 200.)):
            diff = np.diff(x, n=order, axis=0); cost += weight*float(np.sum(diff**2))
            g = 2*weight*diff
            if order == 1:
                grad[:-1] -= g; grad[1:] += g
            else:
                grad[:-2] += g; grad[1:-1] -= 2*g; grad[2:] += g
        worst = 0.
        for frame, (target, positions, rotations) in enumerate(targets):
            d.qpos[:] = original[frame]; d.qpos[adr] = x[frame]
            d.mocap_pos[mc] = objects['position'][frame]; d.mocap_quat[mc] = objects['quaternion_wxyz'][frame]
            kin(m, d)
            image_cost, image_gradient = landmarks.evaluate(m,d,frame,dofs)
            cost += image_cost; grad[frame] += image_gradient
            for body, rotation, weight in [(torso, target, 3e3), (wrists[1], rotations[1], 3000.), (wrists[0], rotations[0], .1)]:
                error = Rotation.from_matrix(d.xmat[body].reshape(3, 3)@rotation.T).as_rotvec()
                mujoco.mj_jacBody(m, d, jp, jr, body)
                cost += weight*float(error@error); grad[frame] += 2*weight*(error@jr[:, dofs])
            for i, weight in ((0, 10.), (1, 1e5)):
                error = d.xpos[wrists[i]]-positions[i]
                mujoco.mj_jacBody(m, d, jp, jr, wrists[i])
                cost += weight*float(error@error); grad[frame] += 2*weight*(error@jp[:, dofs])
            for index, foot in enumerate(feet):
                error=d.xpos[foot]-foot_positions[index]
                rotation=Rotation.from_matrix(d.xmat[foot].reshape(3,3)@foot_rotations[index].T).as_rotvec()
                mujoco.mj_jacBody(m,d,jp,jr,foot)
                cost+=1e6*float(error@error)+1e4*float(rotation@rotation)
                grad[frame]+=2e6*(error@jp[:,dofs])+2e4*(rotation@jr[:,dofs])
            pairs = {}
            for c in stable_contacts(m, d):
                key = tuple(sorted((int(c.geom1), int(c.geom2))))
                if key not in pairs or c.dist < pairs[key].dist: pairs[key] = c
            for c in pairs.values():
                gap = .0005-float(c.dist)
                if gap <= 0: continue
                normal = np.asarray(c.frame[:3]); b1, b2 = map(int, m.geom_bodyid[[c.geom1, c.geom2]])
                p1 = getattr(c, 'point1', c.pos-normal*float(c.dist)/2)
                p2 = getattr(c, 'point2', c.pos+normal*float(c.dist)/2)
                mujoco.mj_jac(m, d, jp, None, p1, b1); mujoco.mj_jac(m, d, j2, None, p2, b2)
                cost += 1e8*gap*gap; grad[frame] -= 2e8*gap*(normal@(j2-jp)[:, dofs])
                worst = max(worst, -float(c.dist))
        calls += 1
        if calls % 20 == 0:
            report = dict(calls=calls, cost=cost, elapsed_seconds=time.time()-started, max_sampled_penetration_m=worst)
            (a.destination/'progress.json').write_text(json.dumps(report, indent=2)); print(json.dumps(report), flush=True)
        return cost/1e4, grad.ravel()/1e4
    initial = baseline.ravel()
    value, gradient = objective(initial)
    directions = [np.sin(np.arange(len(initial))+.37), np.cos(np.arange(len(initial))*.7)]
    checks = []
    for direction in directions:
        direction /= np.linalg.norm(direction); epsilon = 1e-6
        numerical = (objective(initial+epsilon*direction)[0]-objective(initial-epsilon*direction)[0])/(2*epsilon)
        analytic = float(gradient@direction)
        checks.append(dict(analytic=analytic, numerical=numerical, relative_error=abs(analytic-numerical)/max(1., abs(analytic), abs(numerical))))
    (a.destination/'gradient_check.json').write_text(json.dumps(checks, indent=2))
    if max(c['relative_error'] for c in checks) > .03: raise ValueError('Derivative validation failed; no motion written')
    # Cubic B-spline convex-hull bounds enforce joint limits, and bounding
    # every derivative control point bounds velocity over continuous time.
    degree = 3
    knots = np.r_[np.zeros(4), np.arange(12., n-1, 12.), np.full(4, n-1.)]
    count = len(knots)-degree-1
    basis = BSpline.design_matrix(np.arange(n), knots, degree).toarray()
    fps = float(values['fps']); speed = np.deg2rad(90.)/fps
    interval = knots[np.arange(count-1)+degree+1]-knots[np.arange(count-1)+1]
    limits = speed*interval/degree
    difference = np.kron(np.diff(np.eye(count), axis=0), np.eye(width))
    continuity = LinearConstraint(difference, -np.repeat(limits,width), np.repeat(limits,width))
    controls = np.tile(np.mean(baseline,axis=0), (count,1))
    def spline_objective(flat):
        cost, gradient = objective((basis@flat.reshape(count,width)).ravel())
        return cost, (basis.T@gradient.reshape(n,width)).ravel()
    result = minimize(spline_objective, controls.ravel(), jac=True, method='SLSQP',
                      bounds=[tuple(m.jnt_range[j]) for _ in range(count) for j in joints],
                      constraints=[continuity], options=dict(maxiter=350, ftol=1e-8))
    controls = result.x.reshape(count,width)
    derivative_bound = float(np.max(abs(np.diff(controls,axis=0))*degree/interval[:,None]))
    if derivative_bound > speed+1e-6:
        (a.destination/'failure.json').write_text(json.dumps(dict(reason='Continuous speed bound violated', derivative_bound_rad_frame=derivative_bound)))
        raise ValueError('Infeasible speed constraint: no motion saved')
    candidate = original.copy(); candidate[:, adr] = basis@controls
    np.savez(a.destination/'spline_parameters.npz', knots_frames=knots, controls_rad=controls, degree=degree, fps=fps, joint_qpos_addresses=adr)
    unchanged = np.ones(m.nq, bool); unchanged[adr] = False
    assert np.array_equal(candidate[:, unchanged], original[:, unchanged])
    for path, digest in hashes.items(): assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    for item in a.source.iterdir():
        if item.name in ('scene.xml', 'human_parameters.npz', 'scene_parameters.json', 'retarget_receipt.json', 'hand_model.json', 'environment', 'bottle_parameters.json'):
            (a.destination/item.name).symlink_to(item.resolve(), target_is_directory=item.is_dir())
    np.savez(a.destination/'object_motion.npz',**objects)
    values.update(qpos=candidate, root_translation=candidate[:, :3], root_quaternion_wxyz=candidate[:, 3:7], joint_positions=candidate[:, 7:])
    values.pop('body_positions', None); np.savez(a.destination/'g1_motion.npz', **values)
    receipt = dict(candidate_only=True, accepted=False, source=str(a.source.resolve()), input_sha256=hashes,
                   changed_joint_names=[m.joint(j).name for j in joints], root_object_scene_unchanged=False, root_and_scene_unchanged=True, legs_and_fingers_modified=True,
                   object_translation_delta_m=object_delta.tolist(),object_support_lift_m=object_lift,object_orientation_and_relative_trajectory_unchanged=True,
                   objective='Analytically diagnosed object support translation; source upper/lower-body image priors, original grip-relative wrist path, full-room contacts and planted feet with continuous joint-speed bounds',
                   code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), source_image_weight=landmarks.weight, source_image_huber_delta_px=landmarks.huber_delta_px, idle_joint_prior_weight=100., finger_joint_prior_weight=100., working_wrist_rotation_weight=3000., foot_support_shift_m=support_shifts, standing_foot_targets=foot_positions.tolist(), room_proxy_coverage=room['coverage'], room_native_contacts=True, spline_degree=degree, spline_knots_frames=knots.tolist(), continuous_speed_bound_deg_s=float(np.degrees(derivative_bound)*fps), solver_success=bool(result.success), solver_message=str(result.message), iterations=int(result.nit), calls=calls,
                   elapsed_seconds=time.time()-started, max_joint_step_deg=float(np.degrees(abs(np.diff(candidate[:, adr], axis=0)).max())),
                   output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
                   output_object_motion_sha256=hashlib.sha256((a.destination/'object_motion.npz').read_bytes()).hexdigest(),
                   pending=['Full synchronized parent/candidate video', 'Independent subframe collision audit', 'Detailed-room collision audit', 'Continuity and foot support', 'Task semantics and grasp support'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(receipt, indent=2)); print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
