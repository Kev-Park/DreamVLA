"""Compare a material-only candidate against its parent on stable pixels."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('sources', 'audit', 'parent_renders', 'candidate_renders', 'parent_rooms', 'candidate_rooms', 'destination'):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    cv2.setNumThreads(1)
    a.destination.mkdir(parents=True, exist_ok=False)
    rows = []
    for clip in range(1, 7):
        name = f'clip{clip:02d}'
        parent_room = json.loads((a.parent_rooms/name/'room_planes.json').read_text())
        candidate_room = json.loads((a.candidate_rooms/name/'room_planes.json').read_text())
        check = copy.deepcopy(candidate_room)
        check.pop('rear_wall_material_calibration')
        original_color = next(p for p in parent_room['enclosure']['parts'] if p['name'] == 'rear_wall')['material']['basecolor_srgb']
        next(p for p in check['enclosure']['parts'] if p['name'] == 'rear_wall')['material']['basecolor_srgb'] = original_color
        assert check == parent_room, 'Cannot reuse visibility labels after geometry changes'
        receipts = [json.loads((root/name/'render_receipt.json').read_text()) for root in (a.parent_renders, a.candidate_renders)]
        assert receipts[0]['renderer_sha256'] == receipts[1]['renderer_sha256']
        for receipt in receipts:
            for path, expected in receipt['inputs'].items():
                assert sha(Path(path)) == expected
        paths = [a.sources/name/'observed_background.png', a.sources/name/'background_valid.png',
                 a.parent_renders/name/'source_view.png', a.candidate_renders/name/'source_view.png',
                 a.audit/name/'predicted_object_ids.png']
        source, valid, before, after, labels = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in paths]
        assert all(x is not None for x in (source, valid, before, after, labels))
        colors = []
        for image in (source, before, after):
            if image.ndim == 3 and image.shape[2] == 4:
                assert np.all(image[:, :, 3] == 255), 'Transparent pixels require explicit compositing'
                image = image[:, :, :3]
            assert image.ndim == 3 and image.shape[2] == 3
            colors.append(image)
        source, before, after = colors
        h, w = before.shape[:2]
        source = cv2.resize(source, (w, h), interpolation=cv2.INTER_AREA)
        valid = cv2.resize((valid > 0).astype(float), (w, h), interpolation=cv2.INTER_AREA) >= .99999
        report = json.loads((a.audit/name/'object_pixel_error.json').read_text())
        label = next(int(k) for k, v in report['object_ids'].items() if v == 'rear_wall')
        wall = cv2.erode(((labels == label) & valid).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        errors = [np.abs(source.astype(float)-x).mean(-1)/255 for x in (before, after)]
        row = dict(clip=clip, held_out=clip >= 5, background_pixels=int(valid.sum()), wall_pixels=int(wall.sum()),
                   background_mae_before=float(errors[0][valid].mean()), background_mae_after=float(errors[1][valid].mean()),
                   wall_mae_before=float(errors[0][wall].mean()), wall_mae_after=float(errors[1][wall].mean()),
                   input_sha256={str(p): sha(p) for p in paths}, geometry_unchanged=True)
        rows.append(row)
        target = a.destination/name
        target.mkdir()
        cv2.imwrite(str(target/'source_before_after.png'), np.concatenate([source, before, after], axis=1))
        (target/'metrics.json').write_text(json.dumps(row, indent=2))
        print(json.dumps(row), flush=True)
    (a.destination/'summary.json').write_text(json.dumps(dict(complete=True, clips=rows,
        limitation='Stable background RGB error only; predicted wall masks, no semantic or sim-to-real certification'), indent=2))


if __name__ == '__main__':
    main()
