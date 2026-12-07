"""Certify subdivisions of an unchanged rejected surface playback path."""
import argparse,json,os,sys,hashlib
from pathlib import Path
import numpy as np,torch,ipctk
from demo_human_surface import load_surface
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('sequence',type=Path);p.add_argument('rejected',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();dst.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(1);ipctk.set_num_threads(len(os.sched_getaffinity(0)))
z=np.load(a.rejected);seq=np.load(a.sequence);path=z['positions'];times=z['fractions'];faces=z['faces'];first,last=map(int,z['source_frames'])
if last!=first+1 or not np.array_equal(faces,seq['faces']) or not np.allclose(z['offsets'][[0,-1]],seq['offsets'][[first,last]],atol=1e-7,rtol=0):raise ValueError('Endpoint provenance mismatch')
root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src);h=np.load(src/'human_parameters.npz')
model.other_default_pose=torch.tensor(h['incam_other_pose'][first:last+1])
with torch.no_grad():base=model(**{k:torch.tensor(h['incam_'+k][first:last+1]) for k in ['body_pose','betas','global_orient','transl']}).numpy().astype(float)
expected=(1-times[:,None,None])*base[0]+times[:,None,None]*base[1]+z['offsets']
if not np.array_equal(faces,model.faces) or not np.allclose(path,expected,atol=1e-10,rtol=0):raise ValueError('Rejected path does not match source poses')
edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
mesh=ipctk.CollisionMesh(path[0],edges,faces);ccd=ipctk.TightInclusionCCD(tolerance=1e-8,max_iterations=1000000,conservative_rescaling=.8)
nodes=[path[0]];clock=[times[0]];checks=[];splits=[]
def certify(u,v,t0,t1,depth=0):
 fraction=float(ipctk.compute_collision_free_stepsize(mesh,u,v,narrow_phase_ccd=ccd))
 if fraction>=1-1e-12:
  nodes.append(v);clock.append(t1);checks.append(fraction);return
 splits.append(dict(start=float(t0),end=float(t1),depth=depth,fraction=fraction))
 if depth>=10:raise RuntimeError('Unchanged path could not be continuously certified after subdivision')
 midpoint=(u+v)*.5;midtime=(t0+t1)*.5
 if ipctk.has_intersections(mesh,midpoint):raise RuntimeError('Subdivision exposes an intersecting pose')
 certify(u,midpoint,t0,midtime,depth+1);certify(midpoint,v,midtime,t1,depth+1)
try:
 for i in range(len(path)-1):certify(path[i],path[i+1],times[i],times[i+1])
except Exception:
 (dst/'failure.json').write_text(json.dumps(dict(frame=last,subdivisions=splits),indent=2));raise
nodes=np.array(nodes);clock=np.array(clock);offsets=nodes-((1-clock[:,None,None])*base[0]+clock[:,None,None]*base[1]);maximum=float(np.linalg.norm(offsets,axis=-1).max())
if maximum>.02:raise ValueError('Unchanged deformation limit exceeded')
# Fresh independent check of every resulting segment, not cached fractions.
checks=[float(ipctk.compute_collision_free_stepsize(mesh,u,v,narrow_phase_ccd=ccd)) for u,v in zip(nodes[:-1],nodes[1:])]
if min(checks)<1-1e-12:raise RuntimeError('Independent subdivided-path audit failed')
np.savez(dst/f'transition_{last:04d}.npz',fractions=clock,offsets=offsets,source_frames=np.array([first,last]),faces=faces)
row=dict(frame=last,nodes=len(nodes),max_offset_m=maximum,minimum_ccd_fraction=min(checks),endpoints_unchanged=True,scene_checked=False)
(dst/'playback_progress.json').write_text(json.dumps(dict(source=str(src),sequence=str(a.sequence.resolve()),transitions=[row],candidate_only=True),indent=2))
(dst/'subdivision_audit.json').write_text(json.dumps(dict(path_unchanged=True,source_sha256=hashlib.sha256(a.rejected.read_bytes()).hexdigest(),subdivisions=splits,independent_ccd_pass=True,scene_audit_required=True),indent=2));print(json.dumps(row),flush=True)
