"""Save an unchanged linear surface segment for independent CCD subdivision."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch

p = argparse.ArgumentParser(description=__doc__)
for name in ['source', 'sequence', 'destination']:
    p.add_argument(name, type=Path)
p.add_argument('--frames', type=int, nargs='+', required=True)
a = p.parse_args()
src = a.source.resolve()
seq = a.sequence.resolve()
z = np.load(seq)
h = np.load(src/'human_parameters.npz')
if not np.array_equal(z['frames'], np.arange(len(z['frames']))):
    raise ValueError('Requires a contiguous sequence from frame zero')
if len(set(a.frames)) != len(a.frames) or any(not 0 < f < len(z['frames']) for f in a.frames):
    raise ValueError('Invalid transition endpoints')
root = Path.home()/'kevin/GVHMR'
os.chdir(root)
sys.path.insert(0, str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
from demo_human_surface import load_surface
torch.set_num_threads(1)
model = load_surface(SmplxLite().eval(), src)
if not np.array_equal(model.faces, z['faces']):
    raise ValueError('Topology mismatch')
a.destination.mkdir(parents=True, exist_ok=False)
for f in a.frames:
    model.other_default_pose = torch.tensor(h['incam_other_pose'][f-1:f+1])
    with torch.no_grad():
        base = model(**{k: torch.tensor(h['incam_'+k][f-1:f+1])
                        for k in ['body_pose', 'betas', 'global_orient', 'transl']}).numpy().astype(float)
    offsets = z['offsets'][f-1:f+1]
    np.savez(a.destination/f'transition_{f:04d}.npz', positions=base+offsets,
             fractions=np.array([0., 1.]), offsets=offsets,
             source_frames=np.array([f-1, f]), faces=z['faces'])
(a.destination/'snapshot_receipt.json').write_text(json.dumps(dict(
    source=str(src), sequence=str(seq), frames=a.frames, motion_unchanged=True,
    source_sha256={str(q): hashlib.sha256(q.read_bytes()).hexdigest()
                   for q in [src/'human_parameters.npz', seq]},
    scope='Unchanged linear interpolation input; no collision pass implied'), indent=2))
(a.destination/'playback_progress.json').write_text(json.dumps(dict(
    source=str(src), sequence=str(seq), candidate_only=True,
    collision_validation_complete=False,
    transitions=[dict(frame=f, nodes=2, endpoints_unchanged=True,
                      scene_checked=False) for f in a.frames],
    scope='Audit input only; no collision pass implied'), indent=2))
print('LINEAR_TRANSITIONS_SAVED', a.frames, flush=True)
