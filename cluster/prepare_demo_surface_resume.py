"""Reuse a surface prefix only when all consumed pose inputs match exactly."""
import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('old_source',type=Path);p.add_argument('new_source',type=Path);p.add_argument('sequence',type=Path);p.add_argument('destination',type=Path);p.add_argument('--last-frame',type=int,required=True);a=p.parse_args()
if a.destination.exists():raise FileExistsError(a.destination)
old=np.load(a.old_source/'human_parameters.npz');new=np.load(a.new_source/'human_parameters.npz');seq=np.load(a.sequence);n=a.last_frame+1
for name in ['body_pose','betas','global_orient','transl','other_pose']:
 key='incam_'+name
 if not np.array_equal(old[key][:n],new[key][:n]):raise ValueError('Changed prefix input: '+key)
if not np.array_equal(seq['frames'][:n],np.arange(n)):raise ValueError('Prefix is incomplete or out of order')
if not np.isfinite(seq['offsets'][:n]).all() or np.linalg.norm(seq['offsets'][:n],axis=-1).max()>.02:raise ValueError('Invalid prefix surface offsets')
a.destination.parent.mkdir(parents=True,exist_ok=True)
np.savez(a.destination,frames=seq['frames'][:n],offsets=seq['offsets'][:n],faces=seq['faces'])
print('VERIFIED_SURFACE_PREFIX',a.last_frame,flush=True)
