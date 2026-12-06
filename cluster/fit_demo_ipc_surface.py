"""Pose-driven surface correction with IPC barrier and continuous collision checks.

An isolated one-frame pilot. Original skeletal parameters remain the source of
motion; the saved displacement is a cache of this reproducible surface solve.
No posed boolean union or removal of intersecting limbs is performed.
"""
import argparse,json,os,sys
from pathlib import Path
import numpy as np
import torch
import ipctk
from scipy.sparse import coo_matrix,diags,eye,kron
from scipy.sparse.linalg import spsolve
from demo_human_surface import load_surface
from repair_demo_rest_surface import intersections

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame',type=int,default=0);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();dst.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src);h=np.load(src/'human_parameters.npz')
if not 0 <= a.frame < len(h['incam_body_pose']):raise ValueError('Frame outside source motion')
params={k:torch.tensor(h['incam_'+k][a.frame:a.frame+1]) for k in ['body_pose','betas','global_orient','transl']}
other=torch.tensor(h['incam_other_pose'][a.frame:a.frame+1]) if 'incam_other_pose' in h else model.other_default_pose[None].clone()
body=params['body_pose'].clone()
def target(alpha):
    model.other_default_pose=other*alpha
    values=dict(params);values['body_pose']=body*alpha
    with torch.no_grad():return model(**values).numpy()[0].astype(np.float64)
x=target(0);faces=np.asarray(model.faces,dtype=np.int32)
edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
mesh=ipctk.CollisionMesh(x,edges,faces)
if ipctk.has_intersections(mesh,x):raise RuntimeError('Initial canonical shape intersects; refusing unsafe IPC initialization')
adj=coo_matrix((np.ones(2*len(edges)),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(x),len(x))).tocsr()
lap=diags(np.asarray(adj.sum(1)).ravel())-adj
quadratic=kron(eye(len(x))+2*lap,eye(3),format='csc')
barrier=ipctk.BarrierPotential(.001,1e8)
history=[]
def contacts(v):
    c=ipctk.NormalCollisions();c.build(mesh,v,.001);return c
def energy(v,goal,c):
    delta=(v-goal).ravel();return .5*delta@(quadratic@delta)+barrier(c,mesh,v)
for stage,alpha in enumerate(np.linspace(0,1,21)[1:],1):
    goal=target(float(alpha))
    for iteration in range(40):
        c=contacts(x);delta=(x-goal).ravel()
        gradient=quadratic@delta+barrier.gradient(c,mesh,x)
        hessian=quadratic+barrier.hessian(c,mesh,x,ipctk.PSDProjectionMethod.CLAMP)
        step=spsolve(hessian,-gradient).reshape(-1,3)
        if not np.isfinite(step).all():raise RuntimeError('Nonfinite IPC step')
        fraction=float(ipctk.compute_collision_free_stepsize(mesh,x,x+step))
        fraction=min(1.,fraction*.99)
        before=energy(x,goal,c)
        for backtrack in range(24):
            trial=x+step*fraction;tc=contacts(trial)
            if energy(trial,goal,tc)<=before+1e-12:break
            fraction*=.5
        else:raise RuntimeError('IPC energy line search failed')
        x=trial
        if np.linalg.norm(step*fraction,axis=1).max()<1e-5:break
    bad=bool(ipctk.has_intersections(mesh,x))
    row=dict(stage=stage,alpha=float(alpha),iterations=iteration+1,intersections=bad,max_target_error_m=float(np.linalg.norm(x-goal,axis=1).max()),mean_target_error_m=float(np.linalg.norm(x-goal,axis=1).mean()))
    history.append(row);print(json.dumps(row),flush=True)
    np.savez(dst/'surface_progress.npz',positions=x,stage=stage)
    if bad:raise RuntimeError('Independent IPC intersection check failed')
final=target(1);pairs=intersections(x,faces)
np.savez(dst/'surface_corrective.npz',offset=x-final,reference_vertices=final,faces=faces)
receipt=dict(candidate_only=True,source=str(src),source_frame=a.frame,frames_checked=1,ipc_intersections=bool(ipctk.has_intersections(mesh,x)),independent_triangle_crossings=len(pairs),scene_collision_checked=False,original_pose_parameters_preserved=True,history=history)
(dst/'ipc_surface_audit.json').write_text(json.dumps(receipt,indent=2));print('IPC_SURFACE_COMPLETE',flush=True)
