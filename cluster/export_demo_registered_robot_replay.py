"""Export a view-only, camera-registered robot/object replay for the detailed room.

Keeps original joint/object motion and exports compiled MuJoCo visual geometry.
These are derived rendering caches, not replacement parametric scene sources.
No fitting, physics stepping, contact correction, or acceptance is performed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from fit_demo_dreamcontrol_hands import belongs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('motion', 'assembly', 'destination'):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    source = a.motion.resolve()
    inputs = [source / name for name in ('scene.xml', 'g1_motion.npz',
                                        'object_motion.npz', 'retarget_receipt.json')]
    inputs.append(a.assembly.resolve())
    source_change_path = source / 'root_clearance_receipt.json'
    source_change = json.loads(source_change_path.read_text()) if source_change_path.exists() else None
    if source_change is not None:
        if source_change['output_motion_sha256'] != hashlib.sha256(inputs[1].read_bytes()).hexdigest():
            raise ValueError('Source candidate receipt does not match the motion')
        inputs.append(source_change_path)
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    meta = json.loads(inputs[3].read_text())
    assembly = json.loads(a.assembly.read_text())
    camera = assembly['camera']
    if not np.allclose(camera['intrinsics'], meta['camera_intrinsics'], atol=1e-6, rtol=0):
        raise ValueError('Shared intrinsics required')
    transform = np.asarray(camera['camera_to_world_rotation']) @ np.asarray(meta['camera_to_robotworld_rotation']).T
    if not np.allclose(transform.T @ transform, np.eye(3), atol=1e-5, rtol=0):
        raise ValueError('Nonrigid camera mapping')
    transform = Rotation.from_matrix(transform).as_matrix()
    offset = np.asarray(camera['position']) - transform @ meta['camera_position']
    model = mujoco.MjModel.from_xml_path(str(inputs[0]))
    data = mujoco.MjData(model)
    motion = np.load(inputs[1]); objects = np.load(inputs[2])
    qpos = motion['qpos']; fps = float(motion['fps'])
    if qpos.shape[1] != model.nq or len(qpos) != len(objects['position']):
        raise ValueError('Coverage/dimension mismatch')
    pelvis = model.body('pelvis').id; obj = model.body('demo_object').id
    mocap = int(model.body_mocapid[obj])
    if mocap < 0 or fps <= 0:
        raise ValueError('Unsupported object or timebase')
    ids = [g for g in range(model.ngeom)
           if (belongs(model, int(model.geom_bodyid[g]), pelvis)
               or belongs(model, int(model.geom_bodyid[g]), obj))
           and model.geom_group[g] <= 2 and model.geom_rgba[g, 3] > 0]
    arrays = {}; descriptions = []
    for g in ids:
        material = int(model.geom_matid[g])
        color = model.mat_rgba[material] if material >= 0 else model.geom_rgba[g]
        row = dict(id=g, name=model.geom(g).name or f'geom_{g}',
                   body=model.body(int(model.geom_bodyid[g])).name,
                   type=int(model.geom_type[g]), size=model.geom_size[g].tolist(),
                   rgba=color.tolist(), group=int(model.geom_group[g]),
                   object_geometry=belongs(model, int(model.geom_bodyid[g]), obj),
                   material_id=material)
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = int(model.geom_dataid[g]); va = int(model.mesh_vertadr[mesh]); vn = int(model.mesh_vertnum[mesh])
            fa = int(model.mesh_faceadr[mesh]); fn = int(model.mesh_facenum[mesh])
            arrays[f'geom_{g}_vertices'] = model.mesh_vert[va:va + vn].copy()
            arrays[f'geom_{g}_faces'] = model.mesh_face[fa:fa + fn].copy()
        elif model.geom_type[g] not in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE,
                                      mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_CYLINDER,
                                      mujoco.mjtGeom.mjGEOM_BOX):
            raise ValueError(f'Unsupported replay geometry: {row}')
        descriptions.append(row)
    positions = np.empty((len(qpos), len(ids), 3))
    rotations = np.empty((len(qpos), len(ids), 3, 3))
    max_projection_error = 0.
    old_r = np.asarray(meta['camera_to_robotworld_rotation'])
    old_c = np.asarray(meta['camera_position'])
    new_r = np.asarray(camera['camera_to_world_rotation'])
    new_c = np.asarray(camera['position'])
    intrinsics = np.asarray(camera['intrinsics'])
    for frame, q in enumerate(qpos):
        data.qpos[:] = q
        data.mocap_pos[mocap] = objects['position'][frame]
        data.mocap_quat[mocap] = objects['quaternion_wxyz'][frame]
        mujoco.mj_kinematics(model, data)
        original = data.geom_xpos[ids]
        positions[frame] = original @ transform.T + offset
        rotations[frame] = transform @ data.geom_xmat[ids].reshape(-1, 3, 3)
        old_camera = (original - old_c) @ old_r
        new_camera = (positions[frame] - new_c) @ new_r
        visible = (old_camera[:, 2] > .01) & (new_camera[:, 2] > .01)
        u = old_camera[visible] @ intrinsics.T; v = new_camera[visible] @ intrinsics.T
        if len(u):
            max_projection_error = max(max_projection_error, float(np.linalg.norm(u[:, :2] / u[:, 2:] - v[:, :2] / v[:, 2:], axis=1).max()))
    if not np.isfinite(positions).all() or not np.isfinite(rotations).all():
        raise ValueError('Nonfinite replay')
    for path in inputs:
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[str(path)]:
            raise ValueError('Input changed during export')
    a.destination.mkdir(parents=True, exist_ok=False)
    # Uncompressed, directly inspectable rendering cache; sources remain intact.
    np.savez(a.destination / 'replay.npz', positions=positions, rotations=rotations, fps=fps, **arrays)
    receipt = dict(complete=True, frames=len(qpos), fps=fps, geometry=descriptions,
                   source=str(source), camera=camera, input_sha256=hashes,
                   rigid_transform=dict(rotation=transform.tolist(), translation=offset.tolist()),
                   maximum_geometry_center_projection_drift_px=max_projection_error,
                   renderer_groups=[0, 1, 2], motion_modified=False, physics_stepped=False,
                   export_modified_motion=False, source_motion_modified=source_change is not None,
                   source_motion_change=source_change,
                   accepted_integration=False, textures_exported=False,
                   limitations=['View-only registration; known floor/object-table penetrations require correction.',
                                'Compiled visual geometry is a cache; original articulated model and motion remain authoritative.',
                                'Robot/object materials currently export base RGBA only; no texture-fidelity claim.'])
    (a.destination / 'replay_receipt.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps({k: receipt[k] for k in ('complete', 'frames', 'maximum_geometry_center_projection_drift_px')}), flush=True)


if __name__ == '__main__':
    main()
