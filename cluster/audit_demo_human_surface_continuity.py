"""Audit linear playback between saved human surface frames with IPC CCD.

This is a self-collision audit, not scene contact or dynamics certification.
Conservative CCD results below one remain unresolved rather than being rounded
up or reported as verified intersections.
"""
import argparse,json,os,sys
from pathlib import Path
import numpy as np,torch,ipctk
from demo_human_surface import load_surface

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('sequence',type=Path);p.add_argument('--frame-range',type=int,nargs=2);p.add_argument('--output-folder',type=Path);a=p.parse_args()
src=a.source.resolve();seq=a.sequence.resolve();z=np.load(seq);h=np.load(src/'human_parameters.npz')
if not np.array_equal(z['frames'],np.arange(len(z['frames']))):raise ValueError('Requires contiguous source frames')
torch.set_num_threads(1);ipctk.set_num_threads(len(os.sched_getaffinity(0)))
root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src);faces=np.asarray(model.faces,dtype=np.int32)
if not np.array_equal(faces,z['faces']):raise ValueError('Topology mismatch')
edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
ccd=ipctk.TightInclusionCCD(tolerance=1e-6,max_iterations=100000,conservative_rescaling=.8)
output=a.output_folder.resolve() if a.output_folder else seq.parent
output.mkdir(parents=True,exist_ok=True)
mesh=None;previous=None;rows=[];report_path=output/'human_surface_continuity_audit.json'
first,last=a.frame_range if a.frame_range else (0,len(z['frames'])-1)
if not 0<=first<last<len(z['frames']):raise ValueError('Invalid audit range')
for start in range(first,last+1,8):
 end=min(start+8,last+1);params={k:torch.tensor(h['incam_'+k][start:end]) for k in ['body_pose','betas','global_orient','transl']}
 if 'incam_other_pose' in h:model.other_default_pose=torch.tensor(h['incam_other_pose'][start:end])
 with torch.no_grad():vertices=model(**params).numpy().astype(np.float64)+z['offsets'][start:end]
 for k,x in enumerate(vertices):
  frame=start+k
  if mesh is None:mesh=ipctk.CollisionMesh(x,edges,faces)
  row=dict(frame=frame,endpoint_intersection=bool(ipctk.has_intersections(mesh,x)))
  if previous is not None:
   try:
    fraction=float(ipctk.compute_collision_free_stepsize(mesh,previous,x,narrow_phase_ccd=ccd));row.update(certified_linear_fraction=fraction,linear_segment_pass=fraction>=1-1e-12)
   except RuntimeError as error:row.update(linear_segment_pass=False,ccd_error=str(error))
  rows.append(row);previous=x.copy()
 report=dict(source=str(src),sequence=str(seq),frames=rows,frame_range=[first,last],complete=len(rows)==last-first+1,full_source_sequence=first==0 and last+1==len(h['incam_body_pose']),self_collision_pass=not any(t['endpoint_intersection'] or t.get('linear_segment_pass') is False for t in rows),scope='IPC self-intersection and conservative CCD for linear surface playback only; scene/dynamics excluded')
 temp=report_path.with_suffix('.tmp');temp.write_text(json.dumps(report,indent=2));temp.replace(report_path)
 print('CONTINUITY',len(rows),'/',len(z['frames']),'unresolved',sum(t.get('linear_segment_pass') is False for t in rows),flush=True)
