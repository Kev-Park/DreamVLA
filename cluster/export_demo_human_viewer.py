"""Materialize existing parametric human poses for display; never fit or optimize."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import torch
from demo_human_surface import load_surface

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();dst.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
g=Path.home()/'kevin/GVHMR';os.chdir(g);sys.path.insert(0,str(g))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src)
h=np.load(src/'human_parameters.npz');meta=json.loads((src/'retarget_receipt.json').read_text())
offsets=np.load(src/'assembled_surface_sequence.npz') if (src/'assembled_surface_sequence.npz').exists() else None
out=np.lib.format.open_memmap(dst/'human_vertices.npy',mode='w+',dtype='float32',shape=(len(h['incam_body_pose']),len(model.v_template),3))
for f in range(len(out)):
    if 'incam_other_pose' in h:model.other_default_pose=torch.tensor(h['incam_other_pose'][f:f+1])
    with torch.no_grad():v=model(**{k:torch.tensor(h['incam_'+k][f:f+1]) for k in ['body_pose','betas','global_orient','transl']}).numpy()[0]
    if offsets is not None:v=v+offsets['offsets'][f]
    out[f]=v@np.array(meta['camera_to_robotworld_rotation']).T*meta['human_to_robot_scale']+meta['camera_position']
out.flush();np.save(dst/'human_faces.npy',np.array(model.faces))
(dst/'human_display_provenance.json').write_text(json.dumps(dict(source=str(src),candidate_only=True,full_collision_clearance=False),indent=2))
print('DISPLAY_CACHE_READY',dst,flush=True)
