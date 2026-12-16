"""Full-clip hand/object separation and relative-motion evidence, without edits.

No grasp phase is inferred. Near contact is reported for every frame and is not
equated with a stable grasp. The native-manifold static check is diagnostic only.
"""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from audit_demo_primitive_grasp import controls, evaluate
from demo_refined_convex_distance import ConvexDistances, controls as distance_controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    paths = [args.source / name for name in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    model = mujoco.MjModel.from_xml_path(str(paths[0]))
    # Kinematic source XML disables collision processing. Enable it before
    # forward so mesh BVH/contact caches exist for direct distance queries.
    model.opt.disableflags = 0
    model.opt.ccd_tolerance = 1e-10
    model.opt.ccd_iterations = 200
    data = mujoco.MjData(model)
    motion = np.load(paths[1]); objects = np.load(paths[2])
    poses = motion['qpos']; fps = float(motion['fps'])
    assert len(poses) == len(objects['position']) and fps > 0
    oid = model.body('demo_object').id
    mocap = int(model.body_mocapid[oid]); assert mocap >= 0
    object_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == oid and (model.geom_contype[g] or model.geom_conaffinity[g])]
    hands = {}
    for side in ('left', 'right'):
        hands[side] = [g for g in range(model.ngeom) if model.body(int(model.geom_bodyid[g])).name.startswith(side + '_hand_') and (model.geom_contype[g] or model.geom_conaffinity[g])]
    assert object_geoms and all(hands.values()), 'Articulated hand/object colliders required'
    checks = controls()
    distance_checks = distance_controls()
    distances = ConvexDistances(model)
    rows = []; previous = {}; witness = np.zeros(6)
    distance_cap = .02
    for frame, pose in enumerate(poses):
        data.qpos[:] = pose
        data.mocap_pos[mocap] = objects['position'][frame]
        data.mocap_quat[mocap] = objects['quaternion_wxyz'][frame]
        mujoco.mj_forward(model, data)
        rotation = data.xmat[oid].reshape(3, 3)
        row = dict(frame=frame, time_s=frame/fps, hands={})
        for side, geoms in hands.items():
            gaps = {}
            for g in geoms:
                name = model.body(int(model.geom_bodyid[g])).name
                gap = distance_cap
                for h in object_geoms:
                    # The native CCD query is only needed near the surfaces.
                    # Bounding spheres safely exclude distant pairs; retain a
                    # censored value rather than claiming an exact far gap.
                    lower_bound = np.linalg.norm(data.geom_xpos[g]-data.geom_xpos[h])-model.geom_rbound[g]-model.geom_rbound[h]
                    if lower_bound > distance_cap:
                        continue
                    try:
                        gap = min(gap, distances.distance(data, g, h, distance_cap))
                    except ValueError as error:
                        raise ValueError(f'Frame {frame}, geoms {g}/{h}: {error}') from error
                if not np.isfinite(gap): raise ValueError('Nonfinite hand/object distance')
                gaps[name] = min(gap, gaps.get(name, distance_cap))
            wrist = model.body(side + '_wrist_yaw_link').id
            position = rotation.T @ (data.xpos[wrist]-data.xpos[oid])
            orientation = rotation.T @ data.xmat[wrist].reshape(3, 3)
            info = dict(minimum_gap_m=min(gaps.values()), per_body_gap_m=gaps,
                        near_surface_or_overlap_bodies=[name for name, gap in gaps.items() if -1e-7 <= gap <= .001],
                        wrist_position_object_frame_m=position.tolist(),
                        wrist_rotation_object_frame=orientation.tolist())
            if side in previous:
                old_position, old_orientation = previous[side]
                info.update(relative_position_step_m=float(np.linalg.norm(position-old_position)),
                            relative_rotation_step_deg=float(np.degrees(Rotation.from_matrix(orientation @ old_orientation.T).magnitude())))
            previous[side] = (position.copy(), orientation.copy())
            row['hands'][side] = info
        row['static_support'] = evaluate(model, data, oid)
        left_types=model.geom_contype[hands['left']].copy()
        try:
            model.geom_contype[hands['left']]=0
            row['right_hand_static_support']=evaluate(model,data,oid)
        finally:model.geom_contype[hands['left']]=left_types
        rows.append(row)
        if frame % 30 == 0:
            print(json.dumps(dict(frame=frame, right_gap_m=row['hands']['right']['minimum_gap_m'])), flush=True)
    for path, digest in hashes.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    summary = {}
    for side in hands:
        subset = [row['hands'][side] for row in rows]
        summary[side] = dict(minimum_unsigned_separation_m=min(x['minimum_gap_m'] for x in subset),
                             maximum_minimum_gap_m=max(x['minimum_gap_m'] for x in subset),
                             near_surface_or_overlap_frames=[row['frame'] for row in rows if row['hands'][side]['near_surface_or_overlap_bodies']],
                             max_relative_position_step_m=max(x.get('relative_position_step_m', 0.) for x in subset))
    report = dict(complete=True, motion_modified=False, frames=len(rows), fps=fps,
                  input_sha256=hashes, audit_code_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('demo_refined_convex_distance.py'),Path(__file__).with_name('audit_demo_primitive_grasp.py')]}, refined_distance_queries=distances.refined_queries, summary=summary, controls=checks, distance_controls=distance_checks,
                  right_hand_only_gravity_feasible_frames=[row['frame'] for row in rows if row['right_hand_static_support']['gravity_feasible']],
                  static_gravity_feasible_frames=[row['frame'] for row in rows if row['static_support']['gravity_feasible']],
                  collision_geometry='Source box/convex mesh colliders; certified convex-QP positive separation independent of native distance queries',
                  sampling='Every original frame; separate dense collision audit required between frames',
                  distance_cap_m=distance_cap, near_contact_threshold_m=.001,
                  limitations=['No task phases or held intervals inferred; approach gaps are expected.',
                               'Reported distance is unsigned: zero can mean penetration. Use the separate collision audit for signed depth.',
                               'Near-contact static friction-cone support is not loaded contact or dynamics certification.',
                               'Distance values at the cap are censored; native convex collider representation.',
                               'Relative wrist motion is an indicator, not fingertip slip measurement.'])
    args.destination.mkdir(parents=True, exist_ok=False)
    (args.destination/'hand_object_track.json').write_text(json.dumps(report, indent=2))
    (args.destination/'hand_object_samples.json').write_text(json.dumps(rows))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
