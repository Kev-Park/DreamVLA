"""Compare original table colliders with the registered rendered table.

Read-only geometric diagnostic. AABB comparisons are not surface-distance or
collision certificates and do not authorize disabling either representation.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'registration', 'room', 'rendered_room', 'destination'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    files = [a.source/'scene.xml', a.source/'g1_motion.npz', a.registration, a.room, a.rendered_room, Path(__file__)]
    hashes = {str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    m = mujoco.MjModel.from_xml_path(str(files[0])); d = mujoco.MjData(m)
    d.qpos[:] = np.load(files[1])['qpos'][0]; mujoco.mj_forward(m, d)
    registration = json.loads(a.registration.read_text())
    r = np.asarray(registration['rigid_transform']['rotation'])
    t = np.asarray(registration['rigid_transform']['translation'])
    signs = np.asarray(list(itertools.product((-1, 1), repeat=3)))
    native = []
    for g in range(m.ngeom):
        body = m.body(int(m.geom_bodyid[g])).name
        if body != 'demo_table':
            continue
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            points = signs*m.geom_size[g]
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = int(m.geom_dataid[g]); start = int(m.mesh_vertadr[mesh])
            points = m.mesh_vert[start:start+int(m.mesh_vertnum[mesh])]
        elif m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER,
                                mujoco.mjtGeom.mjGEOM_SPHERE):
            rotation = r@d.geom_xmat[g].reshape(3, 3)
            center = r@d.geom_xpos[g]+t
            radius, half_length = m.geom_size[g, :2]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
                extent = np.full(3, radius)
            else:
                radial = np.ones(3) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else np.sqrt(np.sum(rotation[:, :2]**2, axis=1))
                extent = radius*radial+half_length*np.abs(rotation[:, 2])
            native.append(dict(name=m.geom(g).name, collision_enabled=bool(m.geom_contype[g] or m.geom_conaffinity[g]),
                               minimum=(center-extent).tolist(), maximum=(center+extent).tolist()))
            continue
        else:
            raise ValueError(f'Unsupported table geom {m.geom(g).name}')
        points = points@d.geom_xmat[g].reshape(3, 3).T+d.geom_xpos[g]
        points = points@r.T+t
        native.append(dict(name=m.geom(g).name, collision_enabled=bool(m.geom_contype[g] or m.geom_conaffinity[g]),
                           minimum=points.min(axis=0).tolist(), maximum=points.max(axis=0).tolist()))
    scene = trimesh.load(a.room, force='scene', process=False); visual = []
    rendered = trimesh.load(a.rendered_room, force='scene', process=False)
    assert set(scene.graph.nodes_geometry) == set(rendered.graph.nodes_geometry), 'Room node coverage differs'
    checked_nodes = []
    for node in scene.graph.nodes_geometry:
        arrays = []
        for candidate in (scene, rendered):
            transform, key = candidate.graph[node]
            vertices = trimesh.transform_points(candidate.geometry[key].vertices, transform)
            arrays.append(vertices[np.lexsort(vertices.T[::-1])])
        assert arrays[0].shape == arrays[1].shape, f'Room vertex coverage differs: {node}'
        error = float(np.max(np.abs(arrays[0]-arrays[1])))
        if error > 1e-6:
            raise ValueError(f'Audited and rendered geometry differ at {node}: {error} m')
        checked_nodes.append(dict(node=node, maximum_coordinate_difference_m=error))
    for node in scene.graph.nodes_geometry:
        if 'table' not in node.lower():
            continue
        transform, key = scene.graph[node]
        points = trimesh.transform_points(scene.geometry[key].vertices, transform)
        visual.append(dict(name=node, minimum=points.min(axis=0).tolist(), maximum=points.max(axis=0).tolist()))
    comparisons = []
    for n in native:
        lo, hi = np.asarray(n['minimum']), np.asarray(n['maximum'])
        for v in visual:
            vlo, vhi = np.asarray(v['minimum']), np.asarray(v['maximum'])
            inter = float(np.prod(np.maximum(0, np.minimum(hi, vhi)-np.maximum(lo, vlo))))
            union = float(np.prod(hi-lo)+np.prod(vhi-vlo)-inter)
            comparisons.append(dict(native=n['name'], visual=v['name'], aabb_iou=inter/union if union else 0.,
                                    center_distance_m=float(np.linalg.norm((lo+hi-vlo-vhi)/2)),
                                    native_size_m=(hi-lo).tolist(), visual_size_m=(vhi-vlo).tolist()))
    for f, digest in hashes.items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == digest
    report = dict(complete=True, diagnostic_only=True, source=str(a.source), input_sha256=hashes,
                  native=native, visual=visual, comparisons=comparisons,
                  rendered_room_geometry_checks=checked_nodes,
                  limitations=['World-axis bounding boxes, not exact surface comparison.',
                               'No geometry, motion, collision masks or acceptance status modified.'])
    a.destination.parent.mkdir(parents=True, exist_ok=True)
    with a.destination.open('x') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(dict(native_geoms=len(native), visual_parts=len(visual), output=str(a.destination))))


if __name__ == '__main__':
    main()
