"""Fit a shared intrinsic mat color; preserve geometry and hold clips5/6 out."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
for name in ['sources', 'rooms', 'renders', 'destination']:
    p.add_argument(name, type=Path)
a = p.parse_args()
cv2.setNumThreads(1)

def linear(x):
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)

def srgb(x):
    return np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)

rows = []
for clip in range(1, 5):
    name = f'clip{clip:02d}'
    src, render = a.sources / name, a.renders / name
    room_path = a.rooms / name / 'room_planes.json'
    room = json.loads(room_path.read_text())
    receipt = json.loads((render / 'render_receipt.json').read_text())
    assert hashlib.sha256((src / 'source_start.png').read_bytes()).hexdigest() == receipt['source_sha256'] == room['source_sha256']
    predicted = cv2.imread(str(render / 'source_view.png'))
    observed = cv2.imread(str(src / 'observed_background.png'))
    valid = cv2.imread(str(src / 'background_valid.png'), 0)
    assert all(x is not None for x in [predicted, observed, valid])
    height, width = predicted.shape[:2]
    observed = cv2.resize(observed, (width, height), interpolation=cv2.INTER_AREA)[..., ::-1] / 255.
    predicted = predicted[..., ::-1] / 255.
    valid = cv2.resize((valid > 0).astype(np.float32), (width, height), interpolation=cv2.INTER_AREA) > .99999
    mat = room['rubber_mat']; spec = mat['parameters']; cam = room['camera']
    # Use the actual rendered rectangle, not the pre-reconciliation contour.
    angle = np.radians(spec['yaw_degrees'])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    xy = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * np.array(spec['size_xy']) / 2
    xy = xy @ rotation.T + spec['center_xy']
    corners = np.column_stack([xy, np.full(4, mat['thickness_m'])])
    xyz = (corners - cam['position']) @ np.array(cam['camera_to_world_rotation'])
    if np.any(xyz[:, 2] <= 0):
        raise ValueError('Mat crosses camera plane; requires clipped geometry projection')
    pixels = xyz @ np.array(cam['intrinsics']).T
    pixels = pixels[:, :2] / pixels[:, 2:] * [width / 1220, height / 960]
    mask = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(mask, np.round(pixels).astype(np.int32), 255)
    mask = cv2.erode(mask, np.ones((15, 15), np.uint8)) > 0
    valid &= mask & (np.arange(height)[:, None] >= height * .65)
    # Reject strong highlights, colored props and dark stand/table hardware.
    for image in [observed, predicted]:
        valid &= (image.max(-1) - image.min(-1) < .12) & (image.min(-1) > .12) & (image.max(-1) < .65)
    if valid.sum() < 200:
        raise ValueError(f'Insufficient visible mat support in {name}: {valid.sum()}')
    ratio = np.median(linear(observed[valid]) / np.maximum(linear(predicted[valid]), .001), axis=0)
    rows.append(dict(clip=clip, pixels=int(valid.sum()), linear_multiplier=ratio.tolist(),
                     input_sha256={str(q): hashlib.sha256(q.read_bytes()).hexdigest() for q in
                                   [room_path, src/'observed_background.png', src/'background_valid.png', render/'source_view.png']}))
multiplier = np.clip(np.median([r['linear_multiplier'] for r in rows], axis=0), .1, 3.)
a.destination.mkdir(parents=True, exist_ok=False)
for clip in range(1, 7):
    name = f'clip{clip:02d}'
    room = json.loads((a.rooms/name/'room_planes.json').read_text())
    material = room['rubber_mat']['material']
    old = np.array(material['basecolor_rgb'])
    material['basecolor_rgb'] = srgb(np.clip(linear(old) * multiplier, 0, 1)).tolist()
    material['color_encoding'] = 'sRGB'
    material['calibration'] = 'Shared intrinsic appearance fit on stable mat pixels in clips1-4; clips5-6 held out'
    dst = a.destination/name; dst.mkdir()
    (dst/'room_planes.json').write_text(json.dumps(room, indent=2))
(a.destination/'mat_material_receipt.json').write_text(json.dumps(dict(
    candidate_only=True, fit_clips=[1,2,3,4], held_out=[5,6], measurements=rows,
    linear_multiplier=multiplier.tolist(), geometry_and_motion_unchanged=True,
    limitations=['Appearance calibration, not measured albedo.', 'Projected mask may include neutral occluders; rerendered validation required.']), indent=2))
print('MAT_MATERIAL_FIT', multiplier.tolist(), flush=True)
