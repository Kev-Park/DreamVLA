"""Rigidly align an intersection-free skin initializer to a new source pose.

Only initializes the surface solve. Target skeleton, source pose and topology
remain unchanged; the final correction must satisfy its usual deformation cap.
"""
import argparse,json,os,sys
from pathlib import Path
import numpy as np,torch,ipctk
from demo_human_surface import load_surface
p=argparse.ArgumentParser();p.add_argument('target',type=Path);p.add_argument('valid_correction',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame',type=int,default=0);a=p.parse_args()
target=a.target.resolve();source=a.valid_correction.resolve();out=a.destination.resolve()
if out.exists():raise FileExistsError(out)
torch.set_num_threads(1);ipctk.set_num_threads(len(os.sched_getaffinity(0)));root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),target);h=np.load(target/'human_parameters.npz');initial=np.load(source)
if not np.array_equal(initial['faces'],model.faces):raise ValueError('Initializer topology mismatch')
if not 0<=a.frame<len(h['incam_body_pose']):raise ValueError('Frame outside source')
if 'incam_other_pose' in h:model.other_default_pose=torch.tensor(h['incam_other_pose'][a.frame:a.frame+1])
params={k:torch.tensor(h['incam_'+k][a.frame:a.frame+1]) for k in ['body_pose','betas','global_orient','transl']}
with torch.no_grad():reference=model(**params).numpy()[0].astype(float)
vertices=initial['reference_vertices']+initial['offset'];labels=model.lbs_weights.argmax(1).numpy();mask=np.isin(labels,[0,3,6,9,12])
x=vertices[mask];y=reference[mask];xc=x.mean(0);yc=y.mean(0);u,_,vt=np.linalg.svd((x-xc).T@(y-yc));R=vt.T@u.T
if np.linalg.det(R)<0:vt[-1]*=-1;R=vt.T@u.T
registered=(vertices-xc)@R.T+yc;faces=np.asarray(model.faces,dtype=np.int32);edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
mesh=ipctk.CollisionMesh(registered,edges,faces)
if ipctk.has_intersections(mesh,registered):raise RuntimeError('Registered initializer intersects')
out.parent.mkdir(parents=True,exist_ok=True);np.savez(out,reference_vertices=reference,offset=registered-reference,faces=faces,source_frame=a.frame)
out.with_suffix('.json').write_text(json.dumps(dict(target=str(target),initializer=str(source),rigid_rotation=R.tolist(),max_initial_offset_m=float(np.linalg.norm(registered-reference,axis=1).max()),initial_intersections=False,target_pose_preserved=True,final_fit_required=True),indent=2));print('VALID_HUMAN_INITIALIZER',out,flush=True)
