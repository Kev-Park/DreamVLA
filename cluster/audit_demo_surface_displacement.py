"""Locate excessive surface corrections by skeletal region without changing poses."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from demo_human_surface import load_surface

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('source', type=Path)
p.add_argument('progress', type=Path)
p.add_argument('output', type=Path)
p.add_argument('--frame', type=int, required=True)
a = p.parse_args()
src, progress, output = a.source.resolve(), a.progress.resolve(), a.output.resolve()
torch.set_num_threads(1)
root = Path.home()/'kevin/GVHMR'
os.chdir(root)
sys.path.insert(0, str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model = load_surface(SmplxLite().eval(), src)
h = np.load(src/'human_parameters.npz')
f = a.frame
if 'incam_other_pose' in h:
    model.other_default_pose = torch.tensor(h['incam_other_pose'][f:f+1])
with torch.no_grad():
    original = model(**{k: torch.tensor(h['incam_'+k][f:f+1])
                       for k in ['body_pose','betas','global_orient','transl']})[0].numpy()
target = np.load(progress)['positions']
if target.shape != original.shape or not np.isfinite(target).all():
    raise ValueError('Surface progress does not match source topology')
delta = target-original
distance = np.linalg.norm(delta, axis=1)
labels = model.lbs_weights.argmax(1).numpy()
rows = []
for label in np.unique(labels):
    ids = np.flatnonzero(labels == label)
    worst = ids[np.argmax(distance[ids])]
    rows.append(dict(joint=int(label), vertices=len(ids), maximum_m=float(distance[worst]),
                     mean_m=float(distance[ids].mean()), count_over_2cm=int((distance[ids]>.02).sum()),
                     worst_vertex=int(worst), displacement_camera_m=delta[worst].tolist()))
rows.sort(key=lambda r: r['maximum_m'], reverse=True)
names = ['human_parameters.npz','human_surface_model.npz','human_surface_settings.json']
receipt = dict(frame=f, diagnostic_only=True, maximum_m=float(distance.max()),
               count_over_2cm=int((distance>.02).sum()), regions=rows,
               source_sha256={n: hashlib.sha256((src/n).read_bytes()).hexdigest()
                              for n in names if (src/n).exists()},
               progress_sha256=hashlib.sha256(progress.read_bytes()).hexdigest(),
               limitation='Dominant skinning labels locate deformation; not a collision or motion-success certificate.')
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt), flush=True)
