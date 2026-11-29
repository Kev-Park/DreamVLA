"""Serve articulated reconstruction playback in Viser (CPU only, loopback)."""
import argparse
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import viser


def geometry(model, i):
    kind = model.geom_type[i]
    size = model.geom_size[i]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[i]
        v, f = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
        return (model.mesh_vert[v:v + model.mesh_vertnum[mesh]].copy(),
                model.mesh_face[f:f + model.mesh_facenum[mesh]].copy())
    if kind == mujoco.mjtGeom.mjGEOM_PLANE:
        mesh = trimesh.creation.box(extents=[10, 10, .002])
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=2 * size)
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(radius=size[0], height=2 * size[1])
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=size[0])
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        mesh = trimesh.creation.capsule(radius=size[0], height=2 * size[1])
    else:
        raise ValueError(f'Unsupported MuJoCo geometry: {kind}')
    return mesh.vertices, mesh.faces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'kevin/eval_videos/demo_reconstruction')
    parser.add_argument('--port', type=int, default=8087)
    parser.add_argument('--check', action='store_true', help='Validate every clip without starting a server')
    args = parser.parse_args()
    folders = sorted(p for p in args.root.glob('clip*') if (p / 'scene.xml').exists())
    if not folders:
        raise RuntimeError(f'No reconstructed clips in {args.root}')

    def load(folder):
        model = mujoco.MjModel.from_xml_path(str(folder / 'scene.xml'))
        data = mujoco.MjData(model)
        with np.load(folder / 'g1_motion.npz') as archive:
            qpos, fps = archive['qpos'].copy(), float(archive['fps'])
        with np.load(folder / 'object_motion.npz') as archive:
            pos, quat = archive['position'].copy(), archive['quaternion_wxyz'].copy()
        assert qpos.shape[1] == model.nq and len(qpos) == len(pos) == len(quat)
        # Render visual meshes once, excluding their duplicate collision geoms.
        visual_bodies = set(model.geom_bodyid[model.geom_group == 1])
        geometries = {}
        for i in range(model.ngeom):
            if model.geom_group[i] == 0 and model.geom_bodyid[i] in visual_bodies:
                continue
            geometries[i] = geometry(model, i)
        return model, data, qpos, fps, pos, quat, geometries

    if args.check:
        for folder in folders:
            model, data, qpos, fps, pos, quat, geometries = load(folder)
            for frame in (0, len(qpos) - 1):
                data.qpos[:] = qpos[frame]
                data.mocap_pos[0], data.mocap_quat[0] = pos[frame], quat[frame]
                mujoco.mj_forward(model, data)
                assert np.isfinite(data.geom_xpos).all()
            print(folder.name, len(qpos), 'frames;', len(geometries), 'geometries', flush=True)
        return

    server = viser.ViserServer(host='127.0.0.1', port=args.port, label='EMBER articulated reconstruction')
    server.scene.set_up_direction('+z')
    server.gui.add_markdown('**Kinematic reconstruction preview**\n\nScene dimensions are estimated. Flat colors are placeholders; original textures/background are not reconstructed. Object motion follows estimated contact. No physics or success validation.')
    selector = server.gui.add_dropdown('Clip', options=[p.name for p in folders])
    play = server.gui.add_checkbox('Play', initial_value=False)
    speed = server.gui.add_slider('Speed', min=.25, max=2., step=.25, initial_value=1.)
    frame_ui = server.gui.add_slider('Frame', min=0, max=1, step=1, initial_value=0)

    @server.on_client_connect
    def camera(client):
        client.camera.position = (3., -3., 2.)
        client.camera.look_at = (0., 0., .7)

    current, handles = None, {}
    while True:
        started = time.monotonic()
        if selector.value != current:
            for handle in handles.values():
                handle.remove()
            current = selector.value
            model, data, qpos, fps, pos, quat, geometries = load(args.root / current)
            frame_ui.value = 0
            frame_ui.max = len(qpos) - 1
            handles = {}
            for i, (vertices, faces) in geometries.items():
                color = tuple(int(v * 255) for v in np.clip(model.geom_rgba[i, :3], 0, 1))
                handles[i] = server.scene.add_mesh_simple(f'/reconstruction/geom_{i}', vertices, faces,
                    color=color, opacity=float(model.geom_rgba[i, 3]))
            print('Loaded', current, len(qpos), 'frames', flush=True)
        frame = min(int(frame_ui.value), len(qpos) - 1)
        data.qpos[:] = qpos[frame]
        data.mocap_pos[0], data.mocap_quat[0] = pos[frame], quat[frame]
        mujoco.mj_forward(model, data)
        with server.atomic():
            for i, handle in handles.items():
                handle.position = data.geom_xpos[i]
                handle.wxyz = Rotation.from_matrix(data.geom_xmat[i].reshape(3, 3)).as_quat()[[3, 0, 1, 2]]
        if play.value:
            frame_ui.value = (frame + 1) % len(qpos)
        time.sleep(max(.001, 1 / (fps * speed.value) - (time.monotonic() - started)))


if __name__ == '__main__':
    main()
