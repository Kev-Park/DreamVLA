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
    if not source_change_path.exists():
        source_change_path = source / 'motion_adaptation_receipt.json'
    source_change = json.loads(source_change_path.read_text()) if source_change_path.exists() else None
    if source_change is not None:
        if source_change['output_motion_sha256'] != hashlib.sha256(inputs[1].read_bytes()).hexdigest():
            raise ValueError('Source candidate receipt does not match the motion')
        inputs.append(source_change_path)
    bottle_path = source / 'bottle_parameters.json'
    bottle = json.loads(bottle_path.read_text()) if bottle_path.exists() else None
    if bottle is not None:
        inputs.append(bottle_path)
        texture = Path(bottle['material']['basecolor_texture'])
        if hashlib.sha256(texture.read_bytes()).hexdigest() != bottle['material']['texture_sha256']:
            raise ValueError('Bottle surface texture hash mismatch')
        inputs.append(texture)
    geometry_change = source_change
    seen_receipts = set()
    # Motion-only descendants retain geometry from a verified ancestor.
    while bottle is not None and geometry_change is not None and 'bottle_center_local_m' not in geometry_change:
        parent_motion = next((Path(p) for p in geometry_change['input_sha256'] if p.endswith('/g1_motion.npz')), None)
        if parent_motion is None: raise ValueError('Missing geometry ancestry')
        expected = geometry_change['input_sha256'][str(parent_motion)]
        if hashlib.sha256(parent_motion.read_bytes()).hexdigest() != expected: raise ValueError('Parent motion changed')
        parent_receipt = parent_motion.parent / 'motion_adaptation_receipt.json'
        if parent_receipt in seen_receipts or len(seen_receipts) >= 16: raise ValueError('Invalid geometry ancestry')
        seen_receipts.add(parent_receipt)
        parent = json.loads(parent_receipt.read_text())
        if parent['output_motion_sha256'] != expected: raise ValueError('Parent receipt mismatch')
        if hashlib.sha256((parent_motion.parent/'scene.xml').read_bytes()).hexdigest() != hashlib.sha256(inputs[0].read_bytes()).hexdigest():
            raise ValueError('Geometry changed along motion ancestry')
        inputs.extend([parent_motion, parent_receipt, parent_motion.parent/'scene.xml'])
        geometry_change = parent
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
            if bottle is not None and row['object_geometry'] and row['name'].startswith('fitted_bottle_frustum_'):
                if geometry_change is None or 'bottle_center_local_m' not in geometry_change:
                    raise ValueError('Missing fitted-bottle geometry registration')
                # Compiled vertices are expressed in the geom frame. Recover
                # object-local coordinates, then intrinsic lathe coordinates.
                geom_rotation = Rotation.from_quat(model.geom_quat[g][[1,2,3,0]]).as_matrix()
                local = arrays[f'geom_{g}_vertices'] @ geom_rotation.T + model.geom_pos[g]
                center_local = np.asarray(geometry_change['bottle_center_local_m'])
                contact_path = next((Path(p) for p in geometry_change['input_sha256'] if p.endswith('/contact_audit.json')), None)
                if contact_path is None: raise ValueError('Missing bottle axis provenance')
                if hashlib.sha256(contact_path.read_bytes()).hexdigest() != geometry_change['input_sha256'][str(contact_path)]:
                    raise ValueError('Bottle axis provenance changed')
                contact = json.loads(contact_path.read_text())
                axis = np.asarray(contact['fitted_profile_axis_in_mocap_frame']); axis /= np.linalg.norm(axis)
                cross = np.cross([0.,0.,1.],axis)
                turn = Rotation.from_rotvec(cross/max(np.linalg.norm(cross),1e-12)*np.arccos(np.clip(axis[2],-1,1))).as_matrix()
                surface = (local-center_local) @ turn
                uv = np.column_stack((np.mod(np.arctan2(surface[:,1],surface[:,0])/(2*np.pi),1.),
                                      surface[:,2]/bottle['height']+.5))
                corner_uv = uv[arrays[f'geom_{g}_faces']].copy()
                seam = np.ptp(corner_uv[:,:,0],axis=1) > .5
                corner_uv[seam,:,0] += (corner_uv[seam,:,0] < .5)
                if not np.isfinite(corner_uv).all() or uv[:,1].min() < -1e-4 or uv[:,1].max() > 1.0001:
                    raise ValueError('Invalid intrinsic bottle UV coordinates')
                arrays[f'geom_{g}_corner_uv'] = corner_uv
                row['surface_material'] = dict(bottle['material'], uv_method='Object-local lathe, per-corner seam unwrap; repeat U')
                if contact_path not in inputs:
                    inputs.append(contact_path); hashes[str(contact_path)] = hashlib.sha256(contact_path.read_bytes()).hexdigest()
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
                   accepted_integration=False, textures_exported=any('surface_material' in r for r in descriptions),
                   limitations=['View-only registration; known floor/object-table penetrations require correction.',
                                'Compiled visual geometry is a cache; original articulated model and motion remain authoritative.',
                                'Intrinsic fitted-bottle UV/material metadata is exported when present; renderer must explicitly consume it.',
                                'Other robot/object materials export base RGBA only; no full texture-fidelity claim.'])
    (a.destination / 'replay_receipt.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps({k: receipt[k] for k in ('complete', 'frames', 'maximum_geometry_center_projection_drift_px')}), flush=True)


if __name__ == '__main__':
    main()
