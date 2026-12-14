"""Attribute stable-background RGB error to visible parametric scene objects.

Ray masks describe predicted geometry, not ground-truth source segmentation.
JSON assemblies remain authoritative; GLBs are generated caches only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys

import bpy
import cv2
import numpy as np
from mathutils import Vector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('assemblies', 'rooms', 'sources', 'renders', 'destination'):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    builder = Path(__file__).with_name('render_demo_parametric_room.py')
    builder_hash = hashlib.sha256(builder.read_bytes()).hexdigest()
    # Validate the full six-clip set before producing a partial audit.
    for clip in range(1, 7):
        name = f'clip{clip:02d}'
        receipt = json.loads((a.renders/name/'render_receipt.json').read_text())
        if receipt['renderer_sha256'] != builder_hash:
            raise ValueError('Render and geometry builder versions differ')
        for path, expected in receipt['inputs'].items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Render input changed: {path}')
    a.destination.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    results = []
    for clip in range(1, 7):
        name = f'clip{clip:02d}'
        target = a.destination/name
        target.mkdir()
        build = target/'cache'
        argv = sys.argv
        try:
            sys.argv = [str(builder), str(a.assemblies), str(a.rooms), str(build),
                        '--clips', str(clip), '--export-only']
            runpy.run_path(str(builder), run_name='__main__')
        finally:
            sys.argv = argv
        assembly_path = a.assemblies/name/'parametric_assemblies.json'
        room_path = a.rooms/name/'room_planes.json'
        assembly = json.loads(assembly_path.read_text())
        paths = [assembly_path, room_path, a.renders/name/'source_view.png',
                 a.sources/name/'observed_background.png', a.sources/name/'background_valid.png']
        predicted, observed = [cv2.imread(str(p)) for p in paths[2:4]]
        valid = cv2.imread(str(paths[4]), cv2.IMREAD_GRAYSCALE)
        assert predicted is not None and observed is not None and valid is not None
        height, width = predicted.shape[:2]
        observed = cv2.resize(observed, (width, height), interpolation=cv2.INTER_AREA)
        valid = cv2.resize((valid > 0).astype(np.float32), (width, height),
                           interpolation=cv2.INTER_AREA) >= .99999
        camera = assembly['camera']
        K = np.array(camera['intrinsics'])
        rotation = np.array(camera['camera_to_world_rotation'])
        origin = Vector(camera['position'])
        scene = bpy.context.scene
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        names = sorted(obj.name for obj in scene.objects if obj.type == 'MESH')
        lookup = {name: i+1 for i, name in enumerate(names)}
        assert len(names) < 65535
        labels = np.zeros((height, width), np.uint16)
        # Pinhole rays use the same intrinsics and camera convention as the
        # static renderer, with pixel centers scaled to the source resolution.
        for y in range(height):
            for x in range(width):
                u, v = (x+.5)*1220/width, (y+.5)*960/height
                local = np.array([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], 1.])
                direction = rotation@local
                direction /= np.linalg.norm(direction)
                hit, _, _, _, obj, _ = scene.ray_cast(graph, origin, Vector(direction))
                if hit:
                    labels[y, x] = lookup[obj.original.name]
        assert cv2.imwrite(str(target/'predicted_object_ids.png'), labels)
        error = np.abs(observed.astype(float)-predicted.astype(float)).mean(-1)/255.
        rows = []
        for label, name in enumerate(names, 1):
            mask = (labels == label) & valid
            count = int(mask.sum())
            if not count:
                continue
            ys, xs = np.where(mask)
            rows.append(dict(object=name, object_id=label, stable_visible_pixels=count,
                             mean_absolute_srgb_error=float(error[mask].mean()),
                             summed_absolute_srgb_error=float(error[mask].sum()),
                             source_median_rgb=np.median(observed[mask][:, ::-1], axis=0).tolist(),
                             rendered_median_rgb=np.median(predicted[mask][:, ::-1], axis=0).tolist(),
                             bbox_xyxy=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]))
        rows.sort(key=lambda row: -row['summed_absolute_srgb_error'])
        report = dict(clip=clip, complete=True, objects=rows,
                      object_ids={str(value): key for key, value in lookup.items()},
                      background_valid_pixels=int(valid.sum()),
                      stable_pixels_without_geometry=int((valid & (labels == 0)).sum()),
                      input_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                      builder_sha256=builder_hash,
                      limitations=['Object labels are predicted visibility, not source semantic masks or IoU.',
                                   'No antialiasing at boundaries; opaque primary-ray visibility only.',
                                   'RGB error mixes lighting, geometry, texture and camera errors.',
                                   'No behavior, physical-validity or sim-to-real assessment.'])
        (target/'object_pixel_error.json').write_text(json.dumps(report, indent=2))
        results.append(report)
        print('OBJECT_PIXELS', clip, [(r['object'], r['mean_absolute_srgb_error']) for r in rows[:5]], flush=True)
    assert hashlib.sha256(builder.read_bytes()).hexdigest() == builder_hash
    (a.destination/'summary.json').write_text(json.dumps(dict(complete=True, clips=results), indent=2))


if __name__ == '__main__':
    main()
