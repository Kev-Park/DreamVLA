"""Search fitted-bottle placement within a fixed wrist, without editing a trajectory.

This diagnostic removes the arm IK limitation from an enclosure search. A passing
pose still needs inverse wrist placement, sequence fitting and the full audits.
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
from demo_grasp_contacts import gravity_supported, wrench_contacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--frame', type=int, required=True)
    parser.add_argument('--axis', choices=('x', '-x', 'y', '-y', 'z', '-z'), default='z',
                        help='Diagnostic bottle-axis direction in the fixed wrist frame')
    args = parser.parse_args()
    paths = [args.source.resolve()/name for name in
             ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    m = mujoco.MjModel.from_xml_path(str(paths[0]))
    m.opt.disableflags = 0
    d = mujoco.MjData(m)
    seed = np.load(paths[1])['qpos'][args.frame].copy()
    objects = np.load(paths[2])
    oid = m.body('demo_object').id
    mc = int(m.body_mocapid[oid])
    d.qpos[:] = seed
    original_pos = objects['position'][args.frame].copy()
    d.mocap_pos[mc] = original_pos
    d.mocap_quat[mc] = objects['quaternion_wxyz'][args.frame]
    kin(m, d)
    wrist = m.body('right_wrist_yaw_link').id
    rotation = d.xmat[wrist].reshape(3, 3).copy()
    origin = d.xpos[wrist].copy()
    first = m.geom('fitted_bottle_frustum_0').id
    last = m.geom('fitted_bottle_frustum_39').id
    original_center = (d.geom_xpos[first]+d.geom_xpos[last])/2
    original_local = rotation.T@(original_center-origin)
    axis = d.geom_xpos[last]-d.geom_xpos[first]
    axis /= np.linalg.norm(axis)
    local_axis = np.eye(3)['xyz'.index(args.axis[-1])]*( -1 if args.axis.startswith('-') else 1)
    target_axis = rotation@local_axis
    delta_rotation = Rotation.align_vectors([target_axis], [axis])[0]
    original_gravity = m.opt.gravity.copy()
    # Rotate gravity along with the diagnostic bottle, preserving their
    # physical relationship while changing the fixed hand's orientation to it.
    # A future inverse wrist transform must restore the original bottle track.
    m.opt.gravity[:] = delta_rotation.apply(original_gravity)
    original_pos = original_center+delta_rotation.apply(original_pos-original_center)
    object_rotation = delta_rotation*Rotation.from_quat(d.mocap_quat[mc][[1, 2, 3, 0]])
    d.mocap_quat[mc] = object_rotation.as_quat()[[3, 0, 1, 2]]
    d.mocap_pos[mc] = original_pos
    kin(m, d)
    assert np.allclose((d.geom_xpos[first]+d.geom_xpos[last])/2, original_center, atol=1e-8)
    axis = d.geom_xpos[last]-d.geom_xpos[first]
    axis /= np.linalg.norm(axis)
    assert np.allclose(axis, target_axis, atol=1e-8)
    joints = [j for j in range(m.njnt)
              if m.joint(j).name.startswith('right_hand_')
              and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    qa = m.jnt_qposadr[joints]
    hand = [g for g in range(m.ngeom) if m.geom_contype[g]
            and m.body(int(m.geom_bodyid[g])).name.startswith('right_hand_')]
    obj = np.flatnonzero((m.geom_bodyid == oid) & (m.geom_contype != 0))
    pairs = [(g, int(h)) for g in hand for h in obj]
    groups = {digit: [i for i, (g, h) in enumerate(pairs)
                      if '_'+digit+'_' in m.body(int(m.geom_bodyid[g])).name]
              for digit in ('thumb', 'index', 'middle')}
    assert len(joints) == 7 and all(groups.values())
    lo = np.r_[[.06, -.10, -.09], m.jnt_range[joints, 0]]
    hi = np.r_[[.21, .14, .09], m.jnt_range[joints, 1]]

    def evaluate(x):
        d.qpos[:] = seed
        d.qpos[qa] = x[3:]
        d.mocap_pos[mc] = original_pos+rotation@(x[:3]-original_local)
        kin(m, d)
        center = (d.geom_xpos[first]+d.geom_xpos[last])/2
        gaps = np.array([mujoco.mj_geomDistance(m, d, g, h, .10, None)
                         for g, h in pairs])
        directions, digits = [], []
        for indices in groups.values():
            i = min(indices, key=lambda i: gaps[i])
            radial = d.geom_xpos[pairs[i][0]]-center
            radial -= axis*(radial@axis)
            directions.append(radial/max(np.linalg.norm(radial), 1e-9))
            digits.append(gaps[i])
        depths = {g: 0. for g in hand}
        bottle_depths = {g: 0. for g in hand}
        for c in stable_contacts(m, d):
            # Only hand self-contact here: scene/body contacts of the moved
            # diagnostic bottle are outside this canonical search's scope.
            if int(c.geom1) in depths and int(c.geom2) in depths:
                for g in (int(c.geom1), int(c.geom2)):
                    depths[g] = max(depths[g], -float(c.dist))
            for g, h in ((int(c.geom1), int(c.geom2)), (int(c.geom2), int(c.geom1))):
                if g in bottle_depths and h in obj:
                    bottle_depths[g] = max(bottle_depths[g], -float(c.dist))
        opposition = [directions[0]@directions[i] for i in (1, 2)]
        return (gaps, np.array(digits), np.array(opposition),
                np.array(list(depths.values())), np.array(list(bottle_depths.values())))

    def residual(x):
        gaps, digits, opposition, self_depth, bottle_depth = evaluate(x)
        collision = np.maximum(.0001-gaps, 0)*1000
        return np.r_[collision, collision.max()*np.sqrt(len(collision)),
                     self_depth*1000, bottle_depth*1000, np.maximum(digits-.00025, 0)*200,
                     np.maximum(opposition+.5, 0)*10]

    def jacobian(x):
        columns = []
        for j in range(len(x)):
            h = .0002 if j < 3 else .001
            left, right = x.copy(), x.copy()
            left[j], right[j] = max(lo[j], x[j]-h), min(hi[j], x[j]+h)
            columns.append((residual(right)-residual(left))/(right[j]-left[j]))
        return np.column_stack(columns)

    starts = [np.r_[original_local, seed[qa]]]
    rng = np.random.default_rng(20261214)
    # Seed the bottle between distal thumb/index colliders, rather than placing
    # every initial bottle on a wrist-coordinate grid that may sit outside the
    # hand. This changes initialization only; constraints/objective stay fixed.
    tips = {}
    for digit in groups:
        candidates = [g for g in hand if '_'+digit+'_' in m.body(int(m.geom_bodyid[g])).name]
        tips[digit] = max(candidates, key=lambda g: int(m.body(int(m.geom_bodyid[g])).name.split('_')[-2]))
    ranked = []
    # Derive the required opening from this fitted bottle and collider sizes,
    # rather than assuming a generic bottle diameter.
    radial_vertices = []
    for g in obj:
        mesh = int(m.geom_dataid[g])
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError('Expected fitted convex bottle sections')
        start, count = int(m.mesh_vertadr[mesh]), int(m.mesh_vertnum[mesh])
        vertices = np.asarray(m.mesh_vert[start:start+count]) @ d.geom_xmat[g].reshape(3,3).T + d.geom_xpos[g]
        radial = vertices-original_center
        radial -= np.outer(radial@axis, axis)
        radial_vertices.extend(np.linalg.norm(radial,axis=1))
    bottle_radius = float(max(radial_vertices))
    def extent(g, direction):
        return float(np.abs(d.geom_xmat[g].reshape(3,3).T@direction) @ m.geom_aabb[g,3:])
    for _ in range(1200):
        finger = rng.uniform(m.jnt_range[joints, 0], m.jnt_range[joints, 1])
        d.qpos[:] = seed; d.qpos[qa] = finger; kin(m, d)
        thumb, index, middle = [d.geom_xpos[tips[digit]].copy() for digit in ('thumb','index','middle')]
        separation = np.linalg.norm(index-thumb)
        if separation < 1e-8: continue
        direction = (index-thumb)/separation
        thumb_extent, index_extent = [extent(tips[digit],direction) for digit in ('thumb','index')]
        midpoint = (thumb+index+direction*(thumb_extent-index_extent))/2
        local = rotation.T@(midpoint-origin)
        if np.any(local < lo[:3]) or np.any(local > hi[:3]):
            continue
        middle_vector = middle-midpoint
        middle_distance = np.linalg.norm(middle_vector)
        middle_extent = extent(tips['middle'],middle_vector/max(middle_distance,1e-8))
        score = abs(separation-(2*bottle_radius+thumb_extent+index_extent))+abs(middle_distance-(bottle_radius+middle_extent))
        ranked.append((float(score), np.r_[local, finger]))
    ranked.sort(key=lambda row: row[0])
    for _, candidate in ranked:
        if all(np.linalg.norm(candidate[3:]-previous[3:])>.35 for previous in starts):
            starts.append(candidate)
        if len(starts)==10: break
    if len(starts)<4:
        raise ValueError('Insufficient distinct hand-centered starts; do not repeat grid search')
    args.destination.mkdir(parents=True, exist_ok=False)
    rows, parameters = [], []
    for k, start in enumerate(starts):
        fit = least_squares(residual, np.clip(start, lo+1e-6, hi-1e-6),
                            jac=jacobian, bounds=(lo, hi), max_nfev=100)
        gaps, digits, opposition, depths, bottle_depth = evaluate(fit.x)
        try:
            supported = gravity_supported(m, d, oid)
            _, _, contacts = wrench_contacts(m, d, oid)
            error = None
        except ValueError as exc:
            supported, contacts, error = False, [], str(exc)
        row = dict(trial=k, solver_success=bool(fit.success), evaluations=fit.nfev,
                   object_profile_center_in_wrist=fit.x[:3].tolist(),
                   finger_qpos=fit.x[3:].tolist(),
                   max_hand_object_penetration_m=float(max(0, -gaps.min(), bottle_depth.max(initial=0))),
                   max_hand_self_penetration_m=float(depths.max(initial=0)),
                   digit_gaps_m=dict(zip(groups, map(float, digits))),
                   opposition_dots=opposition.tolist(), gravity_feasible=bool(supported),
                   contacts=contacts, diagnostic_error=error)
        rows.append(row)
        parameters.append(fit.x)
        (args.destination/'progress.json').write_text(json.dumps(dict(complete=False, trials=rows), indent=2))
        print('WRIST_ENCLOSURE', k, row['max_hand_object_penetration_m'], supported, flush=True)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == hashes[str(p)] for p in paths)
    np.savez(args.destination/'canonical_parameters.npz', parameters=parameters)
    (args.destination/'report.json').write_text(json.dumps(dict(
        complete=True, accepted=False, candidate_only=True, input_sha256=hashes,
        frame=args.frame, finger_joint_names=[m.joint(j).name for j in joints],
        diagnostic_axis_in_wrist=args.axis,
        initialization='Fixed seed plus distal-thumb/index-centered random hand configurations; 1200 proposal samples',
        initialization_candidates=len(ranked),
        initialization_bottle_radius_m=bottle_radius,
        diagnostic_object_rotation_world=delta_rotation.as_matrix().tolist(),
        original_gravity=original_gravity.tolist(), diagnostic_gravity=m.opt.gravity.tolist(),
        original_profile_center_in_wrist=original_local.tolist(), trials=rows,
        limitations=['Object translated/reoriented relative to fixed wrist for diagnostic search only.',
                     'Gravity rotated with the bottle; physical object/gravity relation preserved. No room gravity or trajectory was edited.',
                     'No trajectory output and no object track modification.',
                     'Static friction-cone feasibility is not a dynamic grasp test.',
                     'Inverse wrist fit, full scene clearance, temporal and source/video audits remain required.']), indent=2))


if __name__ == '__main__':
    main()
