"""Fit shared intrinsic ground materials using eroded predicted visibility masks."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def linear(x):
    return np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4)


def srgb(x):
    return np.where(x <= .0031308, 12.92*x, 1.055*x**(1/2.4)-.055)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('sources', 'rooms', 'renders', 'object_audit', 'destination'):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    cv2.setNumThreads(1)
    rows = []
    for clip in range(1, 5):
        name = f'clip{clip:02d}'
        report_path = a.object_audit/name/'object_pixel_error.json'
        report = json.loads(report_path.read_text())
        for path, expected in report['input_sha256'].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected
        # A material-only iteration can reuse the exact same visibility labels.
        # Check that geometry/camera still match, and that the measured render
        # actually consumed the current room material values.
        room_path = a.rooms/name/'room_planes.json'
        old_room_path = next(Path(p) for p in report['input_sha256'] if Path(p).name == 'room_planes.json')
        old_room = json.loads(old_room_path.read_text())
        current_room = json.loads(room_path.read_text())
        for room in (old_room, current_room):
            room.pop('ground_visibility_calibration', None)
            for object_name in ('floor', 'rubber_mat'):
                room[object_name].pop('material')
        if old_room != current_room:
            raise ValueError('Visibility labels cannot be reused after geometry/camera changes')
        render_receipt_path = a.renders/name/'render_receipt.json'
        render_receipt = json.loads(render_receipt_path.read_text())
        if render_receipt['inputs'].get(str(room_path.resolve())) != hashlib.sha256(room_path.read_bytes()).hexdigest():
            raise ValueError('Measured render does not match current room parameters')
        label_path = a.object_audit/name/'predicted_object_ids.png'
        labels = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)
        rendered = cv2.imread(str(a.renders/name/'source_view.png'))
        source = cv2.imread(str(a.sources/name/'observed_background.png'))
        valid = cv2.imread(str(a.sources/name/'background_valid.png'), 0)
        assert all(x is not None for x in (labels, rendered, source, valid))
        height, width = rendered.shape[:2]
        observed = cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA)[..., ::-1]/255.
        predicted = rendered[..., ::-1]/255.
        valid = cv2.resize((valid > 0).astype(np.float32), (width, height), interpolation=cv2.INTER_AREA) >= .99999
        for object_name in ('floor', 'rubber_mat'):
            label = int(next(k for k, v in report['object_ids'].items() if v == object_name))
            mask = cv2.erode((labels == label).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            mask &= valid
            # Reject source colored props, near-black hardware and highlights.
            for image in (observed, predicted):
                mask &= (image.max(-1)-image.min(-1) < .12) & (image.min(-1) > .12) & (image.max(-1) < .75)
            count = int(mask.sum())
            if count < 200:
                raise ValueError(f'Insufficient stable support: {name}/{object_name}: {count}')
            ratio = np.median(linear(observed[mask])/np.maximum(linear(predicted[mask]), .001), axis=0)
            rows.append(dict(clip=clip, object=object_name, pixels=count,
                             approximate_linear_multiplier=ratio.tolist(),
                             source_median_rgb=np.median(observed[mask], axis=0).tolist(),
                             rendered_median_rgb=np.median(predicted[mask], axis=0).tolist(),
                             audit_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
                             measurement_render_sha256=hashlib.sha256((a.renders/name/'source_view.png').read_bytes()).hexdigest(),
                             measurement_receipt_sha256=hashlib.sha256(render_receipt_path.read_bytes()).hexdigest(),
                             geometry_camera_labels_revalidated=True,
                             labels_sha256=hashlib.sha256(label_path.read_bytes()).hexdigest()))
    multipliers = {name: np.clip(np.median([r['approximate_linear_multiplier'] for r in rows if r['object'] == name], axis=0), .05, 2.)
                   for name in ('floor', 'rubber_mat')}
    a.destination.mkdir(parents=True, exist_ok=False)
    updates = []
    for clip in range(1, 7):
        name = f'clip{clip:02d}'
        path = a.rooms/name/'room_planes.json'
        room = json.loads(path.read_text())
        changes = {}
        for object_name, multiplier in multipliers.items():
            material = room[object_name]['material']
            original = np.array(material['basecolor_rgb'])
            encoded = material['color_encoding']
            if encoded not in ('linear', 'sRGB'):
                raise ValueError(f'Unknown color encoding {encoded}')
            albedo = linear(original) if encoded == 'sRGB' else original
            updated = np.clip(albedo*multiplier, 0, 1)
            material['basecolor_rgb'] = (srgb(updated) if encoded == 'sRGB' else updated).tolist()
            material['calibration'] = 'Shared intrinsic correction on eroded predicted visibility and stable neutral source pixels; clips1-4 only'
            changes[object_name] = dict(before=original.tolist(), after=material['basecolor_rgb'], color_encoding=encoded)
        room['ground_visibility_calibration'] = dict(candidate_only=True, fit_clips=[1, 2, 3, 4], held_out_clips=[5, 6],
            geometry_camera_motion_unchanged=True, source_projection_texture=False,
            limitation='Predicted masks can include source geometry mismatches; approximate appearance fit, not measured albedo.')
        destination = a.destination/name
        destination.mkdir()
        (destination/'room_planes.json').write_text(json.dumps(room, indent=2))
        updates.append(dict(clip=clip, input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), changes=changes))
    report = dict(candidate_only=True, accepted=False, fit_clips=[1, 2, 3, 4], held_out_clips=[5, 6],
                  measurements=rows, updates=updates, multipliers={k: v.tolist() for k, v in multipliers.items()},
                  limitations=['Requires source/shifted/overview renders and quantitative remeasurement.',
                               'Visibility masks are predictions; source segmentation remains incomplete.',
                               'Changes intrinsic materials only; no projection textures or geometry edits.'])
    (a.destination/'ground_material_receipt.json').write_text(json.dumps(report, indent=2))
    print('GROUND_MATERIAL', report['multipliers'], flush=True)


if __name__ == '__main__':
    main()
