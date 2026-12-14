"""Compare the moving collider and parametric bottle to their approximate seed mask.

No geometry, motion, or mask is fitted or changed. The annotation is not ground
truth and is not a SAM segmentation. Standalone silhouettes omit occlusion.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
import trimesh

from fit_demo_dreamcontrol_hands import belongs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('motion', 'assembly', 'replay_receipt', 'mask_manifest', 'video', 'destination'):
        parser.add_argument(name, type=Path)
    a = parser.parse_args(); cv2.setNumThreads(1)
    manifest = json.loads(a.mask_manifest.read_text())
    image_path = a.mask_manifest.parent / manifest['image']
    image = cv2.imread(str(image_path))
    if image is None: raise ValueError('Missing annotated source image')
    cap = cv2.VideoCapture(str(a.video)); ok, frame = cap.read(); cap.release()
    if not ok or not np.array_equal(frame, image):
        raise ValueError('Annotated source is not the exact decoded first frame; determine timestamp first')
    assembly = json.loads(a.assembly.read_text()); replay = json.loads(a.replay_receipt.read_text())
    if hashlib.sha256(image_path.read_bytes()).hexdigest() != assembly['source_sha256']:
        raise ValueError('Assembly/source image mismatch')
    camera = assembly['camera']
    if camera != replay['camera']: raise ValueError('Registration camera mismatch')
    target = np.zeros(image.shape[:2], dtype=np.uint8)
    annotation = next(item for item in manifest['objects'] if item['name'] == 'bottle')
    cv2.fillPoly(target, [np.asarray(poly, np.int32) for poly in annotation['polygons']], 1)
    r = np.asarray(camera['camera_to_world_rotation']); c = np.asarray(camera['position']); k = np.asarray(camera['intrinsics'])
    transform = np.asarray(replay['rigid_transform']['rotation']); offset = np.asarray(replay['rigid_transform']['translation'])
    def rasterize(meshes):
        mask = np.zeros_like(target)
        for vertices, faces in meshes:
            xyz = (vertices - c) @ r
            if np.any(xyz[:, 2] <= .01): raise ValueError('Geometry crosses camera plane')
            pixels = xyz @ k.T; pixels = np.rint(pixels[:, :2] / pixels[:, 2:]).astype(np.int32)
            for face in faces: cv2.fillConvexPoly(mask, pixels[face], 1)
        return mask
    model = mujoco.MjModel.from_xml_path(str(a.motion / 'scene.xml')); data = mujoco.MjData(model)
    motion = np.load(a.motion / 'g1_motion.npz'); objects = np.load(a.motion / 'object_motion.npz')
    obj = model.body('demo_object').id; mocap = int(model.body_mocapid[obj])
    data.qpos[:] = motion['qpos'][0]; data.mocap_pos[mocap] = objects['position'][0]; data.mocap_quat[mocap] = objects['quaternion_wxyz'][0]
    mujoco.mj_kinematics(model, data)
    moving_meshes = []
    for geom in range(model.ngeom):
        if not belongs(model, int(model.geom_bodyid[geom]), obj): continue
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]): continue
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_CYLINDER:
            raise ValueError('Expected cylinder bottle collider')
        mesh = trimesh.creation.cylinder(radius=model.geom_size[geom, 0], height=2 * model.geom_size[geom, 1], sections=128)
        vertices = mesh.vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        moving_meshes.append((vertices @ transform.T + offset, mesh.faces))
    if not moving_meshes: raise ValueError('No bottle colliders')
    spec = assembly['reference_frame_task_object']
    if spec['type'] != 'bottle': raise ValueError('Expected parametric bottle')
    vertices = []; faces = []; count = 128
    for row in spec['profile']:
        for j in range(count):
            angle = 2 * np.pi * j / count
            vertices.append(np.asarray(spec['base_position']) + spec['height'] * np.array(
                [row['radius_fraction'] * np.cos(angle), row['radius_fraction'] * np.sin(angle), row['height_fraction']]))
    for i in range(len(spec['profile']) - 1):
        for j in range(count):
            x = i * count + j; y = i * count + (j + 1) % count
            faces.extend([[x, y, y + count], [x, y + count, x + count]])
    for base in (0, (len(spec['profile']) - 1) * count):
        faces.extend([[base, base + j, base + j + 1] for j in range(1, count - 1)])
    masks = dict(moving_collision_bottle=rasterize(moving_meshes),
                 parametric_visual_bottle=rasterize([(np.asarray(vertices), np.asarray(faces))]))
    edge = lambda mask: (mask > 0) & (cv2.erode(mask, np.ones((3, 3), np.uint8)) == 0)
    target_edge = edge(target)
    target_distance = cv2.distanceTransform((~target_edge).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    a.destination.mkdir(parents=True, exist_ok=False); rows = {}
    for name, mask in masks.items():
        boundary = edge(mask)
        predicted_distance = cv2.distanceTransform((~boundary).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        distances = np.r_[target_distance[boundary], predicted_distance[target_edge]]
        ys, xs = np.where(mask > 0)
        rows[name] = dict(mask_iou=float(np.logical_and(mask, target).sum() / np.logical_or(mask, target).sum()),
                          mean_symmetric_boundary_error_px=float(distances.mean()),
                          p95_symmetric_boundary_error_px=float(np.quantile(distances, .95)),
                          predicted_bbox_xyxy=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
        overlay = image.copy(); overlay[target_edge] = [255, 0, 255]; overlay[boundary] = [0, 255, 0]
        cv2.putText(overlay, f'{name}: magenta approximate annotation; green prediction', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 1)
        cv2.imwrite(str(a.destination / f'{name}.png'), overlay)
        cv2.imwrite(str(a.destination / f'{name}_mask.png'), mask * 255)
    inputs = [a.assembly, a.replay_receipt, a.mask_manifest, image_path, a.video,
              a.motion / 'scene.xml', a.motion / 'g1_motion.npz', a.motion / 'object_motion.npz']
    report = dict(complete=True, source_video_frame=0, source_frame_identity_exact=True,
                  assembly_declared_source_frame_fraction=spec.get('source_frame_fraction'),
                  comparisons=rows, mask_provenance=manifest['mask_status'],
                  input_sha256={str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
                  geometry_and_motion_unchanged=True,
                  limitations=['Approximate manual seed mask, not independently validated ground truth.',
                               'Single-frame standalone silhouettes; no full-clip occlusion, texture or grasp validation.',
                               'Rasterized at source resolution with 128 angular samples.',
                               'Different placements are retained, so this measures combined shape/placement error.'])
    (a.destination / 'outline_audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(rows), flush=True)


if __name__ == '__main__':
    main()
