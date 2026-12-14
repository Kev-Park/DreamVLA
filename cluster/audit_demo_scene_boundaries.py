"""Diagnostic scene-boundary distances to observed edges; no semantic matches.

Uses existing ray visibility labels, never RGB render edges. Texture edges can
produce falsely good distances, so this is a prioritization aid, not mask IoU.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def distances(edges):
    if not edges.any():
        raise ValueError('No observed edges')
    return cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('object_audit', type=Path)
    p.add_argument('destination', type=Path)
    a = p.parse_args()
    cv2.setNumThreads(1)
    # Analytic distance control, including identity and five-pixel translation.
    control = np.zeros((32, 32), bool)
    control[:, 10] = True
    measured = distances(control)
    assert np.allclose(measured[:, 10], 0) and np.allclose(measured[:, 15], 5)
    inputs = []
    for clip in range(1, 7):
        root = a.object_audit / f'clip{clip:02d}'
        report = json.loads((root/'object_pixel_error.json').read_text())
        for path, expected in report['input_sha256'].items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Changed input: {path}')
        inputs.append((root, report))
    a.destination.mkdir(parents=True, exist_ok=False)
    results = []
    for clip, (root, report) in enumerate(inputs, 1):
        paths = {Path(p).name: Path(p) for p in report['input_sha256']}
        label_path = root/'predicted_object_ids.png'
        labels = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)
        assert labels is not None and labels.dtype == np.uint16
        height, width = labels.shape
        observed = cv2.imread(str(paths['observed_background.png']))
        valid = cv2.imread(str(paths['background_valid.png']), 0)
        assert observed is not None and valid is not None
        observed = cv2.resize(observed, (width, height), interpolation=cv2.INTER_AREA)
        valid = cv2.resize((valid > 0).astype(np.float32), (width, height), interpolation=cv2.INTER_AREA) >= .99999
        # Exclude motion-mask borders and image margins, not just missing pixels.
        valid = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        gray = cv2.GaussianBlur(cv2.cvtColor(observed, cv2.COLOR_BGR2GRAY), (3, 3), .8)
        thresholds = [(25, 75), (50, 150), (75, 225)]
        edges = [(cv2.Canny(gray, lo, hi) > 0) & valid for lo, hi in thresholds]
        fields = [distances(e) for e in edges]
        # A removed/unstable edge must not become a huge geometry-error claim.
        # Censor a query whenever an unsupported pixel is nearer than its edge.
        supported_radius = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        overlay = observed.copy()
        overlay[edges[1]] = (255, 255, 0)
        rows = []
        for label, name in report['object_ids'].items():
            mask = (labels == int(label)).astype(np.uint8)
            boundary = (mask > 0) & (cv2.erode(mask, np.ones((3, 3), np.uint8)) == 0) & valid
            count = int(boundary.sum())
            if count < 10:
                continue
            metrics = []
            for threshold, field in zip(thresholds, fields):
                supported = boundary & (field + 1 < supported_radius)
                d = field[supported]
                metrics.append(dict(canny_thresholds=threshold, supported_boundary_pixels=int(d.size),
                                    supported_fraction=float(d.size/count),
                                    mean_px=float(d.mean()) if d.size else None,
                                    median_px=float(np.median(d)) if d.size else None,
                                    p95_px=float(np.percentile(d, 95)) if d.size else None,
                                    fraction_over_5px=float((d > 5).mean()) if d.size else None))
            ys, xs = np.where(boundary)
            rows.append(dict(object=name, boundary_pixels=count, metrics=metrics,
                             bbox_xyxy=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]))
            supported = fields[1] + 1 < supported_radius
            overlay[boundary & ~supported] = (0, 165, 255)
            overlay[boundary & supported & (fields[1] <= 5)] = (0, 255, 0)
            overlay[boundary & supported & (fields[1] > 5)] = (0, 0, 255)
        rows.sort(key=lambda r: -r['metrics'][1]['supported_boundary_pixels']*(r['metrics'][1]['fraction_over_5px'] or 0))
        target = a.destination/f'clip{clip:02d}'
        target.mkdir()
        assert cv2.imwrite(str(target/'boundary_overlay.png'), overlay)
        row = dict(clip=clip, objects=rows, resolution=[width, height],
                   label_sha256=hashlib.sha256(label_path.read_bytes()).hexdigest(),
                   source_audit_sha256=hashlib.sha256((root/'object_pixel_error.json').read_bytes()).hexdigest(),
                   legend='cyan: observed Canny edge; green/red: supported predicted boundary within/beyond 5px; orange: insufficient stable support',
                   limitations=['Nearest image edge is not a matched semantic outline.',
                                'Texture/shadow edges may falsely lower distances; missing edges may raise them.',
                                'Only visible stable pixels; no hidden geometry or motion assessment.'])
        (target/'boundary_report.json').write_text(json.dumps(row, indent=2))
        results.append(row)
        print('BOUNDARIES', clip, [(r['object'], r['metrics'][1]['mean_px'], r['metrics'][1]['supported_boundary_pixels']) for r in rows[:5]], flush=True)
    (a.destination/'summary.json').write_text(json.dumps(dict(complete=True, clips=results), indent=2))


if __name__ == '__main__':
    main()
