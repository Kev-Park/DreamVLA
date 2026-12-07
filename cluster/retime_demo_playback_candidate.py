"""Fit monotone subframe times to an unchanged, unaccepted surface path.

The output still requires independent self CCD and scene checks.
"""
import argparse,json,os,sys
from pathlib import Path
import numpy as np,torch
from scipy.optimize import minimize_scalar
from demo_human_surface import load_surface
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('rejected',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
src=a.source.resolve();z=np.load(a.rejected);dst=a.destination.resolve()
if dst.exists():raise FileExistsError(dst)
first,last=map(int,z['source_frames'])
if last!=first+1:raise ValueError('Expected one source-frame transition')
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
m=load_surface(SmplxLite().eval(),src);h=np.load(src/'human_parameters.npz');m.other_default_pose=torch.tensor(h['incam_other_pose'][first:last+1])
with torch.no_grad():base=m(**{k:torch.tensor(h['incam_'+k][first:last+1]) for k in ['body_pose','betas','global_orient','transl']}).numpy().astype(float)
if not np.array_equal(m.faces,z['faces']):raise ValueError('Surface topology mismatch')
old=z['fractions'];path=(1-old[:,None,None])*base[0]+old[:,None,None]*base[1]+z['offsets']
if old[0]!=0 or old[-1]!=1 or np.any(np.diff(old)<=0):raise ValueError('Invalid source times')
times=old.copy();delta=base[1]-base[0];quadratic=np.einsum('ij,ij->i',delta,delta)
# Intersect the exact per-vertex feasible time intervals. A least-squares
# clock (or independent narrow time windows) can reject a valid geometric
# path merely because its worst vertex moves differently from the average.
# This changes only subframe timestamps, never geometry or frame endpoints.
lower=np.zeros(len(times));upper=np.ones(len(times));limit=.02-1e-9
for i in range(len(times)):
    displacement=path[i]-base[0]
    linear=np.einsum('ij,ij->i',displacement,delta)
    constant=np.einsum('ij,ij->i',displacement,displacement)-limit**2
    moving=quadratic>1e-20
    if np.any(constant[~moving]>0):raise ValueError('Stationary vertex exceeds deformation bound')
    discriminant=linear[moving]**2-quadratic[moving]*constant[moving]
    if np.any(discriminant<0):raise ValueError('Geometric path exceeds bound at every timestamp')
    root=np.sqrt(discriminant)
    lower[i]=max(0.,float(np.max((linear[moving]-root)/quadratic[moving])))
    upper[i]=min(1.,float(np.min((linear[moving]+root)/quadratic[moving])))
lower[0]=upper[0]=0.;lower[-1]=upper[-1]=1.
spacing=1e-9
for i in range(1,len(times)):lower[i]=max(lower[i],lower[i-1]+spacing)
for i in range(len(times)-2,-1,-1):upper[i]=min(upper[i],upper[i+1]-spacing)
if np.any(lower>upper):raise ValueError('No monotone clock satisfies the unchanged 2 cm bound')
for i in range(1,len(times)-1):
    displacement=path[i]-base[0];linear=np.einsum('ij,ij->i',displacement,delta);constant=np.einsum('ij,ij->i',displacement,displacement)
    error=lambda t:float(np.max(constant-2*t*linear+t*t*quadratic))
    bounds=(max(lower[i],times[i-1]+spacing),upper[i])
    fit=minimize_scalar(error,bounds=bounds,method='bounded',options=dict(xatol=1e-12))
    times[i]=fit.x
if np.any(np.diff(times)<=0):raise ValueError('Lost monotonicity')
offset=path-((1-times[:,None,None])*base[0]+times[:,None,None]*base[1])
maximum=float(np.linalg.norm(offset,axis=-1).max());old_max=float(np.linalg.norm(z['offsets'],axis=-1).max())
dst.parent.mkdir(parents=True,exist_ok=True)
report=dict(source=str(src),rejected=str(a.rejected),source_frames=[first,last],old_max_offset_m=old_max,new_max_offset_m=maximum,maximum_time_shift_seconds=float(np.max(np.abs(times-old))/30),geometric_path_unchanged=True,independent_ccd_and_scene_required=True)
dst.with_suffix('.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if maximum>.02:raise ValueError('Unchanged path cannot satisfy the 2 cm deformation bound through retiming')
np.savez(dst,positions=path,fractions=times,offsets=offset,source_frames=z['source_frames'],faces=z['faces'])
