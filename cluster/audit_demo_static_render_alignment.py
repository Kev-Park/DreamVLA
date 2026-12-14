"""Compare scene renders on observed, temporally stable background pixels only."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('sources', type=Path)
p.add_argument('destination', type=Path)
p.add_argument('--renders', type=Path, nargs='+', required=True)
p.add_argument('--clips', type=int, nargs='+', choices=range(1, 7), default=list(range(1, 7)))
a = p.parse_args()
# Reject incomplete render sets before writing a partial audit directory.
for render_root in a.renders:
    for clip in dict.fromkeys(a.clips):
        name = f'clip{clip:02d}'
        for path in [a.sources/name/n for n in ('source_start.png','observed_background.png','background_valid.png')] + [render_root/name/n for n in ('source_view.png','render_receipt.json')]:
            if not path.is_file(): raise FileNotFoundError(path)
        receipt = json.loads((render_root/name/'render_receipt.json').read_text())
        for path, expected in receipt.get('inputs', {}).items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Render input changed: {path}')
a.destination.mkdir(parents=True, exist_ok=False)
cv2.setNumThreads(1)
rows = []
for render_root in a.renders:
    for clip in dict.fromkeys(a.clips):
        name = f'clip{clip:02d}'
        src = a.sources / name
        render = render_root / name
        paths = [src / 'source_start.png', src / 'observed_background.png', src / 'background_valid.png',
                 render / 'source_view.png', render / 'render_receipt.json']
        receipt = json.loads(paths[-1].read_text())
        assert hashlib.sha256(paths[0].read_bytes()).hexdigest() == receipt['source_sha256']
        observed = cv2.imread(str(paths[1]))
        valid = cv2.imread(str(paths[2]), cv2.IMREAD_GRAYSCALE)
        predicted = cv2.imread(str(paths[3]))
        assert observed is not None and valid is not None and predicted is not None
        assert observed.shape[:2] == valid.shape
        height, width = predicted.shape[:2]
        assert abs(observed.shape[1] / observed.shape[0] - width / height) < 1e-6
        observed = cv2.resize(observed, (width, height), interpolation=cv2.INTER_AREA)
        # Keep only target pixels supported by valid source pixels throughout.
        valid = cv2.resize((valid > 0).astype(np.float32), (width, height), interpolation=cv2.INTER_AREA) >= .99999
        assert valid.sum() > 500
        error = np.abs(observed.astype(float) - predicted.astype(float)).mean(-1) / 255.
        tiles = []
        for y in range(0, height, 60):
            for x in range(0, width, 60):
                m = valid[y:y+60, x:x+60]
                if m.sum() < 100:
                    continue
                e = error[y:y+60, x:x+60][m]
                tiles.append(dict(x=x, y=y, width=min(60, width-x), height=min(60, height-y),
                                  pixels=int(m.sum()), mean_absolute_srgb_error=float(e.mean()),
                                  summed_absolute_error=float(e.sum())))
        tiles.sort(key=lambda t: -t['summed_absolute_error'])
        row = dict(clip=clip, render_candidate=render_root.name, valid_pixels=int(valid.sum()),
                   coverage_fraction=float(valid.mean()), mean_absolute_srgb_error=float(error[valid].mean()),
                   p95_absolute_srgb_error=float(np.percentile(error[valid], 95)),
                   largest_error_tiles=tiles[:12],
                   input_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
                   limitations=['Observed temporal-median background mask only; moving/uncertain pixels excluded.',
                                'Static image error mixes camera, geometry, material and lighting errors.',
                                'No occluded-geometry, novel-view, motion, collision or sim-to-real certification.'])
        out = a.destination / render_root.name / name
        out.mkdir(parents=True)
        heat = cv2.applyColorMap(np.clip(error * 255 * 2, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        heat[~valid] = 0
        comparison = np.concatenate([observed, predicted, heat], axis=1)
        assert cv2.imwrite(str(out / 'background_comparison.png'), comparison)
        assert cv2.imwrite(str(out / 'valid_mask.png'), valid.astype(np.uint8) * 255)
        (out / 'static_alignment.json').write_text(json.dumps(row, indent=2))
        rows.append(row)
        print('STATIC_ALIGNMENT', render_root.name, clip, row['mean_absolute_srgb_error'], flush=True)
(a.destination / 'static_alignment_summary.json').write_text(json.dumps(
    dict(complete=True, requested_clips=list(dict.fromkeys(a.clips)),
         all_six_clips=set(a.clips) == set(range(1, 7)), rows=rows), indent=2))
