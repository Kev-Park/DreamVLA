"""Sample robot/object clearance against per-part convex room proxies.

Broad-phase checks cover all static GLB nodes at the sampled times. Nearby parts
use convex hulls of their rendered vertices, never a single hull of the room.
Concave parts may produce false-positive penetration; this is a diagnostic.
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError
import trimesh

from fit_demo_dreamcontrol_hands import belongs
from demo_feature_support_distance import ConvexDistances, controls as distance_controls


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('motion', 'replay_receipt', 'room_glb', 'destination'):
        p.add_argument(name, type=Path)
    p.add_argument('--pose-file', type=Path, help='Audit one saved qpos and its declared source frame instead of a trajectory')
    a = p.parse_args()
    files = [a.motion / n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    files += [a.replay_receipt, a.room_glb, Path(__file__), Path(__file__).with_name("demo_refined_convex_distance.py"), Path(__file__).with_name("demo_support_convex_distance.py")]
    files.append(Path(__file__).with_name('demo_feature_support_distance.py'))
    if a.pose_file: files.append(a.pose_file)
    hashes = {str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    receipt = json.loads(a.replay_receipt.read_text())
    if not receipt['complete'] or receipt['motion_modified']:
        raise ValueError('Expected unchanged replay registration')
    for f in files[:3]:
        recorded = receipt['input_sha256']
        expected = recorded.get(str(f.resolve()), recorded.get(str(f.absolute())))
        if expected != hashes[str(f.resolve())]:
            raise ValueError('Replay/source mismatch')
    rotation = np.asarray(receipt['rigid_transform']['rotation'])
    translation = np.asarray(receipt['rigid_transform']['translation'])
    original = mujoco.MjModel.from_xml_path(str(files[0])); data = mujoco.MjData(original)
    motion = np.load(files[1]); objects = np.load(files[2]); qpos = motion['qpos']
    fps = float(motion['fps'])
    if len(qpos) != len(objects['position']) or len(qpos) != len(objects['quaternion_wxyz']):
        raise ValueError('Coverage mismatch')
    source_frame = None
    if a.pose_file:
        candidate = np.load(a.pose_file)
        source_frame = int(candidate['source_frame'])
        if candidate['qpos'].shape != (original.nq,) or not 0 <= source_frame < len(qpos):
            raise ValueError('Expected a single pose and valid source frame')
        qpos = candidate['qpos'][None, :]
        objects = {key: objects[key][source_frame:source_frame+1] for key in ('position','quaternion_wxyz')}
    pelvis = original.body('pelvis').id; obj = original.body('demo_object').id
    mocap = int(original.body_mocapid[obj])
    if mocap < 0: raise ValueError('Expected tracked mocap object')
    tracked = [g for g in range(original.ngeom)
               if (belongs(original, int(original.geom_bodyid[g]), pelvis)
                   or belongs(original, int(original.geom_bodyid[g]), obj))
               and (original.geom_contype[g] or original.geom_conaffinity[g])]
    if not tracked: raise ValueError('No moving colliders')
    states = []; union_min = np.full(3, np.inf); union_max = -union_min
    velocity = np.zeros(original.nv)
    for frame in range(len(qpos)):
        for fraction in ([0, .25, .5, .75] if frame + 1 < len(qpos) else [0]):
            q = qpos[frame].copy(); pos = objects['position'][frame].copy(); quat = objects['quaternion_wxyz'][frame].copy()
            if fraction:
                mujoco.mj_differentiatePos(original, velocity, 1., qpos[frame], qpos[frame + 1])
                mujoco.mj_integratePos(original, q, velocity, fraction)
                pos = (1 - fraction) * pos + fraction * objects['position'][frame + 1]
                other = objects['quaternion_wxyz'][frame + 1]
                quat = (1 - fraction) * quat + fraction * (other if quat @ other >= 0 else -other)
            quat /= np.linalg.norm(quat)
            data.qpos[:] = q; data.mocap_pos[mocap] = pos; data.mocap_quat[mocap] = quat
            mujoco.mj_kinematics(original, data)
            centers = data.geom_xpos[tracked] @ rotation.T + translation
            radius = original.geom_rbound[tracked, None]
            union_min = np.minimum(union_min, (centers - radius).min(axis=0))
            union_max = np.maximum(union_max, (centers + radius).max(axis=0))
            states.append((frame, fraction, q, pos, quat))
    if not np.isfinite([union_min, union_max]).all(): raise ValueError('Invalid swept bounds')
    scene = trimesh.load(a.room_glb, force='scene', process=False)
    tree = ET.parse(files[0]); root = tree.getroot(); world = root.find('worldbody')
    asset = root.find('asset')
    if asset is None: asset = ET.SubElement(root, 'asset')
    coverage = []; candidates = []
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        vertices = trimesh.transform_points(scene.geometry[key].vertices, transform)
        record = dict(node=node, vertices=len(vertices))
        if node == 'task_bottle' or node.startswith('crate_'):
            record['status'] = 'excluded_frozen_task_object_replaced_by_moving_object'
        elif not np.isfinite(vertices).all() or len(vertices) == 0:
            record['status'] = 'unsupported_invalid_vertices'
        elif np.any(vertices.max(axis=0) < union_min) or np.any(vertices.min(axis=0) > union_max):
            record['status'] = 'outside_sampled_moving_bounds'
        else:
            try:
                hull = ConvexHull(vertices)
                points = vertices[hull.vertices]
                old_points = (points - translation) @ rotation
                # Float64 inline vertices avoid an extra lossy mesh conversion.
                name = f'registered_room_hull_{len(candidates)}'
                if root.find(f".//geom[@name='{name}']") is not None: raise ValueError('Name collision')
                ET.SubElement(asset, 'mesh', name=name, vertex=' '.join(format(float(v), '.17g') for v in old_points.ravel()))
                ET.SubElement(world, 'geom', name=name, type='mesh', mesh=name, contype='0', conaffinity='0', density='0')
                record.update(status='convex_proxy', hull_vertices=len(points), geom_name=name)
                candidates.append(record)
            except QhullError as error:
                record.update(status='unsupported_degenerate_hull', error=str(error).splitlines()[0])
        coverage.append(record)
    if not candidates: raise ValueError('No nearby room geometry')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode')); d = mujoco.MjData(model)
    model.opt.disableflags = 0  # Refresh mesh BVH/collision caches before direct distance queries.
    # Append-only names must not change the original robot/object model.
    tracked_new = [model.geom(original.geom(g).name).id for g in tracked]
    proxies = [model.geom(r['geom_name']).id for r in candidates]
    worst = {}; samples = []; query_count = 0
    support_proxies = [proxies[i] for i, r in enumerate(candidates)
                       if r['node'] in ('floor', 'rubber_mat')]
    feet = {side: [g for g in tracked_new
                   if model.body(int(model.geom_bodyid[g])).name.startswith(side + '_ankle_roll')]
            for side in ('left', 'right')}
    distance_control_report=distance_controls()
    distances=ConvexDistances(model)
    support_samples = []
    for frame, fraction, q, pos, quat in states:
        d.qpos[:] = q; d.mocap_pos[mocap] = pos; d.mocap_quat[mocap] = quat
        mujoco.mj_fwdPosition(model, d)
        # Query positive gaps too: absence of penetration is not proof of support.
        support = dict(frame=frame, fraction=fraction)
        for side, geoms in feet.items():
            gaps = [float(distances.distance(d, g, p, .1))
                    for g in geoms for p in support_proxies]
            query_count += len(gaps)
            if gaps and not np.isfinite(gaps).all():
                raise ValueError('Nonfinite support gap')
            support[side + '_minimum_gap_m'] = min(gaps) if gaps else None
        support_samples.append(support)
        depth = 0.
        for geom in tracked_new:
            delta = d.geom_xpos[proxies] - d.geom_xpos[geom]
            radii = model.geom_rbound[proxies] + model.geom_rbound[geom]
            nearby = np.flatnonzero((delta * delta).sum(axis=1) <= radii * radii)
            for index in nearby:
                proxy = proxies[index]
                gap = float(mujoco.mj_geomDistance(model, d, geom, proxy, .02, None)); query_count += 1
                if not np.isfinite(gap): raise ValueError('Nonfinite distance query')
                depth = max(depth, -gap)
                if gap < 0:
                    key = f'{model.geom(geom).name} / {candidates[index]["node"]}'
                    if -gap > worst.get(key, {}).get('depth_m', 0):
                        worst[key] = dict(depth_m=-gap, frame=frame, fraction=fraction,
                                          body=model.body(int(model.geom_bodyid[geom])).name)
        samples.append(dict(frame=frame, fraction=fraction, maximum_proxy_depth_m=depth))
    for f in files:
        if hashlib.sha256(f.read_bytes()).hexdigest() != hashes[str(f.resolve())]:
            raise ValueError('Input changed during audit')
    unsupported = [r for r in coverage if r['status'].startswith('unsupported')]
    report = dict(support_distance_controls=distance_control_report, refined_distance_queries=distances.refined_queries, distance_state_update="mj_fwdPosition with collision processing enabled", code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), complete=True, all_static_nodes_accounted_for=not unsupported,
                  single_pose_only=bool(a.pose_file), source_frame=source_frame,
                  frames=len(qpos), samples=len(samples), sampling_hz=fps * 4, narrow_phase_queries=query_count,
                  maximum_proxy_depth_m=max(r['maximum_proxy_depth_m'] for r in samples),
                  samples_over_1mm=sum(r['maximum_proxy_depth_m'] > .001 for r in samples),
                  worst_pairs=dict(sorted(worst.items(), key=lambda item: -item[1]['depth_m'])),
                  static_node_coverage=coverage, input_sha256=hashes,
                  moving_bounds_room_world=[union_min.tolist(), union_max.tolist()],
                  accepted_integration=False, original_files_unchanged=True,
                  foot_support=dict(
                      available=bool(support_proxies) and all(feet.values()),
                      distance_cap_m=.1,
                      support_nodes=[r['node'] for r in candidates if r['node'] in ('floor', 'rubber_mat')],
                      note='Certified nonnegative convex gap per foot; zero is touch or overlap, never a penetration-depth certificate. Values at 0.1m are censored. No load/balance inference.',
                      summary={side: dict(
                          minimum_gap_m=min(s[side + '_minimum_gap_m'] for s in support_samples),
                          maximum_gap_m=max(s[side + '_minimum_gap_m'] for s in support_samples),
                          samples_gap_over_2mm=sum(s[side + '_minimum_gap_m'] > .002 for s in support_samples))
                          for side in feet if feet[side] and support_proxies}),
                  limitations=['Per-part convex proxies can fill concavities: reported overlaps need exact-geometry follow-up.',
                               'MuJoCo collision hulls, not visual robot triangles; no force or grasp validation.',
                               'Static task object is excluded because its paired moving colliders are checked instead.',
                               'Four samples per frame interval; broad-phase coverage applies only to these sampled times.',
                               'Robot self-collision and robot/moving-object collision are not repeated here.'])
    a.destination.mkdir(parents=True, exist_ok=False)
    (a.destination / 'room_hull_audit.json').write_text(json.dumps(report, indent=2))
    (a.destination / 'sample_depths.json').write_text(json.dumps(samples))
    (a.destination / 'foot_support_samples.json').write_text(json.dumps(support_samples))
    print(json.dumps({k: report[k] for k in ('complete', 'all_static_nodes_accounted_for', 'samples', 'maximum_proxy_depth_m', 'samples_over_1mm')}), flush=True)


if __name__ == '__main__':
    main()
