"""Export a source-matched corrective frame from a stable sequence snapshot."""
import argparse,os,sys
from pathlib import Path
import numpy as np,torch
from demo_human_surface import load_surface
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('sequence',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame',type=int,required=True);a=p.parse_args()
if a.destination.exists():raise FileExistsError(a.destination)
source=a.source.resolve();sequence=np.load(a.sequence.resolve());destination=a.destination.resolve()
matches=np.flatnonzero(sequence['frames']==a.frame)
if len(matches)!=1:raise ValueError('Requested frame absent or duplicated')
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),source);h=np.load(source/'human_parameters.npz')
if not np.array_equal(model.faces,sequence['faces']):raise ValueError('Surface topology mismatch')
if 'incam_other_pose' in h:model.other_default_pose=torch.tensor(h['incam_other_pose'][a.frame:a.frame+1])
params={k:torch.tensor(h['incam_'+k][a.frame:a.frame+1]) for k in ['body_pose','betas','global_orient','transl']}
with torch.no_grad():reference=model(**params).numpy()[0]
destination.parent.mkdir(parents=True,exist_ok=True)
np.savez(destination,reference_vertices=reference,offset=sequence['offsets'][matches[0]],faces=model.faces,source_frame=a.frame)
print('EXPORTED_SURFACE_FRAME',a.frame,flush=True)
