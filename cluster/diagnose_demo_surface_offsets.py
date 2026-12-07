"""Locate a failed surface correction by skinning joint without changing it."""
import argparse,json,os,sys
from pathlib import Path
import numpy as np,torch
from demo_human_surface import load_surface

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('progress',type=Path);p.add_argument('--frame',type=int,required=True);a=p.parse_args()
src=a.source.resolve();progress=a.progress.resolve();torch.set_num_threads(1)
root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
m=load_surface(SmplxLite().eval(),src);h=np.load(src/'human_parameters.npz')
params={k:torch.tensor(h['incam_'+k][a.frame:a.frame+1]) for k in ['body_pose','betas','global_orient','transl']}
if 'incam_other_pose' in h:m.other_default_pose=torch.tensor(h['incam_other_pose'][a.frame:a.frame+1])
with torch.no_grad():base=m(**params)[0].numpy()
target=np.load(progress)['positions'];delta=target-base;distance=np.linalg.norm(delta,axis=1);labels=m.lbs_weights.argmax(1).numpy()
rows=[]
for label in np.unique(labels):
 mask=labels==label
 rows.append(dict(joint=int(label),maximum_m=float(distance[mask].max()),vertices_over_5mm=int((distance[mask]>.005).sum()),mean_displacement_m=delta[mask].mean(0).tolist()))
report=dict(source=str(src),frame=a.frame,maximum_m=float(distance.max()),groups=sorted(rows,key=lambda r:r['maximum_m'],reverse=True),read_only=True)
(progress.parent/'surface_offset_diagnosis.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
