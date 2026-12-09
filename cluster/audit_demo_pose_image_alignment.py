"""Read-only dense pose/detector comparison; no fitting or motion mutation."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('source', type=Path)
p.add_argument('destination', type=Path)
p.add_argument('--clip', required=True, type=int)
a = p.parse_args()
root = Path.home() / 'kevin'
os.chdir(root / 'GVHMR')
sys.path.insert(0, str(root / 'GVHMR'))
from hmr4d.utils.body_model.smplx_lite import SmplxLiteCoco17

torch.set_num_threads(1)
source = a.source.resolve() / 'human_parameters.npz'
detector_path = root / f'eval_videos/demo_reconstruction/clip{a.clip:02d}/preprocess/vitpose.pt'
h = np.load(source)
detector = torch.load(detector_path, map_location='cpu').numpy()
n = len(h['incam_body_pose'])
assert detector.shape == (n, 17, 3)
model = SmplxLiteCoco17().eval()
points = []
with torch.no_grad():
    for f in range(n):
        if 'incam_other_pose' in h:
            model.other_default_pose = torch.tensor(h['incam_other_pose'][f:f+1])
        joints = model(**{k: torch.tensor(h['incam_' + k][f:f+1])
                          for k in ['body_pose', 'betas', 'global_orient', 'transl']})[0].numpy()
        projected = joints @ h['K_fullimg'][f].T
        assert np.isfinite(projected).all() and (projected[:, 2] > 0).all()
        points.append(projected[:, :2] / projected[:, 2:])
pixels = np.array(points)
error = np.linalg.norm(pixels - detector[..., :2], axis=-1)
valid = (detector[..., 2] >= .5) & np.isfinite(detector).all(-1)
assert valid.any()

def stats(mask):
    v = error[mask]
    return dict(count=int(len(v)), median_px=float(np.median(v)),
                mean_px=float(v.mean()), p95_px=float(np.percentile(v, 95))) if len(v) else dict(count=0)

frame_mean = np.array([error[f, valid[f]].mean() if valid[f].any() else np.nan for f in range(n)])
worst = np.argsort(np.nan_to_num(frame_mean, nan=-1))[-6:][::-1]
selected = sorted(set(worst.tolist() + np.linspace(0, n-1, 6).astype(int).tolist()))
a.destination.mkdir(parents=True, exist_ok=False)
movie = root / f'incoming/demo_vid/clip{a.clip:02d}.mov'
cap = cv2.VideoCapture(str(movie))
assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == n
for f in selected:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, im = cap.read()
    assert ok
    for j in np.flatnonzero(valid[f]):
        target = tuple(np.rint(detector[f, j, :2]).astype(int))
        estimate = tuple(np.rint(pixels[f, j]).astype(int))
        cv2.line(im, target, estimate, (0, 0, 255), 1)
        cv2.circle(im, target, 4, (255, 255, 0), -1)
        cv2.circle(im, estimate, 3, (0, 255, 0), -1)
    cv2.putText(im, f'Frame {f}: cyan detector; green regenerated COCO joints',
                (15, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
    assert cv2.imwrite(str(a.destination / f'alignment_{f:04d}.png'), im)
cap.release()
np.savez(a.destination / 'dense_alignment.npz', pixels=pixels, detector=detector,
         error_px=error, valid=valid, per_frame_mean_px=frame_mean)
report = dict(frames=n, clip=a.clip, overall=stats(valid),
              per_joint={str(j): stats(valid & (np.arange(17)[None, :] == j)) for j in range(17)},
              worst_frames=worst.tolist(), overlay_frames=selected,
              input_sha256={str(q): hashlib.sha256(q.read_bytes()).hexdigest() for q in [source, detector_path]},
              limitations=['Detector agreement is not ground-truth 3D accuracy or task success.',
                           'Standard COCO anatomical regressor regenerated from current parameters; custom skin and surface offsets excluded.',
                           'No camera, pose, contact, or timing changes; no collision certification.'])
(a.destination / 'image_alignment_audit.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report), flush=True)
