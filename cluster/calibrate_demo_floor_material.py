"""Fit shared intrinsic floor color on clips1-4; reserve5-6 for measurement."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
for key in ['sources', 'rooms', 'renders', 'destination']:
    p.add_argument(key, type=Path)
a = p.parse_args()
cv2.setNumThreads(1)

def linear(x):
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)

measurements = []
for clip in [1, 2, 3, 4]:
    name = f'clip{clip:02d}'
    source = a.sources / name
    render = a.renders / name
    receipt = json.loads((render / 'render_receipt.json').read_text())
    assert hashlib.sha256((source/'source_start.png').read_bytes()).hexdigest() == receipt['source_sha256']
    image = cv2.imread(str(source/'observed_background.png'))
    mask = cv2.imread(str(source/'background_valid.png'), cv2.IMREAD_GRAYSCALE)
    predicted = cv2.imread(str(render/'source_view.png'))
    assert image is not None and mask is not None and predicted is not None
    height, width = predicted.shape[:2]
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)[..., ::-1] / 255.
    valid = cv2.resize((mask > 0).astype(np.float32), (width, height), interpolation=cv2.INTER_AREA) >= .99999
    predicted = predicted[..., ::-1] / 255.
    # Conservative diagnostic support: stable lower-frame pixels whose current
    # render is bright, excluding dark mat/supports and bright source objects.
    valid[:int(height*.8)] = False
    valid &= (predicted.min(-1) > .55) & (image.max(-1) < .6)
    assert valid.sum() > 500
    observed_median = np.median(image[valid], axis=0)
    predicted_median = np.median(predicted[valid], axis=0)
    measurements.append(dict(clip=clip, support_pixels=int(valid.sum()),
        observed_median_srgb=observed_median.tolist(), rendered_median_srgb=predicted_median.tolist(),
        approximate_linear_multiplier=(linear(observed_median)/linear(predicted_median)).tolist(),
        input_sha256={str(q): hashlib.sha256(q.read_bytes()).hexdigest() for q in
                      [source/'observed_background.png', source/'background_valid.png', render/'source_view.png']}))
multiplier = np.median([x['approximate_linear_multiplier'] for x in measurements], axis=0)
assert np.isfinite(multiplier).all() and (multiplier > 0).all()
multiplier = np.clip(multiplier, .02, 1.)
a.destination.mkdir(parents=True, exist_ok=False)
updates = []
for clip in range(1, 7):
    name = f'clip{clip:02d}'
    source = a.rooms/name/'room_planes.json'
    room = json.loads(source.read_text())
    material = room['floor']['material']
    original = np.array(material['basecolor_rgb'])
    # Existing renderer consumes this floor field directly in linear space.
    material['basecolor_rgb'] = np.clip(original * multiplier, 0, 1).tolist()
    material['color_encoding'] = 'linear'
    material['calibration'] = 'Shared appearance correction fitted on stable lower-frame support in clips1-4'
    room['floor_material_calibration'] = dict(candidate_only=True, fit_clips=[1,2,3,4], held_out_clips=[5,6],
        geometry_unchanged=True, source_camera_projection=False, approximate_linear_multiplier=multiplier.tolist(),
        limitation='Approximate floor support and view-transform compensation, not measured physical albedo.')
    target = a.destination/name
    target.mkdir()
    (target/'room_planes.json').write_text(json.dumps(room, indent=2))
    updates.append(dict(clip=clip, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                        original_linear=original.tolist(), fitted_linear=material['basecolor_rgb']))
report = dict(candidate_only=True, measurements=measurements, updates=updates,
              fit_clips=[1,2,3,4], held_out_clips=[5,6], approximate_linear_multiplier=multiplier.tolist(),
              requires_rerendered_measurement=True, no_geometry_or_motion_changes=True)
(a.destination/'floor_calibration_receipt.json').write_text(json.dumps(report, indent=2))
print('FLOOR_CALIBRATION', multiplier.tolist(), flush=True)
