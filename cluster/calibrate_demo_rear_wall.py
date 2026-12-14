"""Fit one intrinsic rear-wall color on four views, reserving views 5–6.

Visibility labels are predicted geometry, not semantic ground truth. Erosion
reduces edge contamination; rerendered held-out error determines usefulness.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def linear(x):
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def srgb(x):
    return np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('rooms', 'sources', 'renders', 'pixel_audit', 'destination'):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    cv2.setNumThreads(1)
    measurements = []
    for clip in range(1, 5):
        name = f'clip{clip:02d}'
        report = json.loads((a.pixel_audit/name/'object_pixel_error.json').read_text())
        for path, expected in report['input_sha256'].items():
            if sha(Path(path)) != expected:
                raise ValueError(f'Audit input changed: {path}')
        label = next(int(k) for k, v in report['object_ids'].items() if v == 'rear_wall')
        paths = [a.pixel_audit/name/'predicted_object_ids.png',
                 a.sources/name/'observed_background.png', a.sources/name/'background_valid.png',
                 a.renders/name/'source_view.png']
        labels = cv2.imread(str(paths[0]), cv2.IMREAD_UNCHANGED)
        observed = cv2.imread(str(paths[1]))
        valid = cv2.imread(str(paths[2]), cv2.IMREAD_GRAYSCALE)
        rendered = cv2.imread(str(paths[3]))
        if any(x is None for x in (labels, observed, valid, rendered)):
            raise ValueError('Missing calibration image')
        h, w = labels.shape
        observed = cv2.resize(observed, (w, h), interpolation=cv2.INTER_AREA)
        valid = cv2.resize((valid > 0).astype(float), (w, h), interpolation=cv2.INTER_AREA) >= .99999
        mask = cv2.erode(((labels == label) & valid).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if mask.sum() < 500:
            raise ValueError('Insufficient interior wall support')
        source_rgb = np.median(observed[mask][:, ::-1] / 255., axis=0)
        render_rgb = np.median(rendered[mask][:, ::-1] / 255., axis=0)
        measurements.append(dict(clip=clip, pixels=int(mask.sum()), source_rgb=source_rgb.tolist(),
                                 render_rgb=render_rgb.tolist(),
                                 multiplier=(linear(source_rgb)/np.maximum(linear(render_rgb), 1e-5)).tolist(),
                                 inputs={str(p): sha(p) for p in paths}))
    multiplier = np.clip(np.median([r['multiplier'] for r in measurements], axis=0), .25, 4.)
    if not np.isfinite(multiplier).all():
        raise ValueError('Invalid color fit')
    a.destination.mkdir(parents=True, exist_ok=False)
    updates = []
    for clip in range(1, 7):
        name = f'clip{clip:02d}'
        path = a.rooms/name/'room_planes.json'
        original = json.loads(path.read_text())
        room = copy.deepcopy(original)
        wall = next(p for p in room['enclosure']['parts'] if p['name'] == 'rear_wall')
        old = wall['material']['basecolor_srgb']
        new = srgb(np.clip(linear(np.asarray(old))*multiplier, 0, 1)).tolist()
        wall['material']['basecolor_srgb'] = new
        # Confirm that no other field changed before adding provenance.
        check = copy.deepcopy(room)
        next(p for p in check['enclosure']['parts'] if p['name'] == 'rear_wall')['material']['basecolor_srgb'] = old
        assert check == original
        room['rear_wall_material_calibration'] = dict(fit_clips=[1, 2, 3, 4], held_out_clips=[5, 6],
            linear_multiplier=multiplier.tolist(), geometry_unchanged=True,
            source_view_texture_projection=False, candidate_only=True)
        target = a.destination/name
        target.mkdir()
        (target/'room_planes.json').write_text(json.dumps(room, indent=2))
        updates.append(dict(clip=clip, source=str(path), source_sha256=sha(path), before=old, after=new))
    receipt = dict(candidate_only=True, measurements=measurements, updates=updates,
                   multiplier=multiplier.tolist(), geometry_and_motion_unchanged=True,
                   requires_rerender=True, limitation='Appearance fit under inferred lighting, not measured albedo')
    (a.destination/'rear_wall_calibration.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
