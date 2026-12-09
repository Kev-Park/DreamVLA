"""Find a CCD-checked surface path between unchanged corrected endpoints.

The skeletal source and frame timing remain unchanged. This candidate skin
path requires a separate scene audit before playback; it is not promoted here.
"""
import argparse,json,os,sys
from pathlib import Path
import numpy as np,torch,ipctk,mujoco
from scipy.sparse import coo_matrix,diags,eye,kron
from scipy.sparse.linalg import cg,spsolve,factorized,LinearOperator
from demo_human_surface import load_surface
from demo_ground_clearance import ground_height
from demo_static_scene_mesh import static_box_surface

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('sequence',type=Path);p.add_argument('destination',type=Path);p.add_argument('--reverse-solve',action='store_true');g=p.add_mutually_exclusive_group();g.add_argument('--frame',type=int);g.add_argument('--frame-range',type=int,nargs=2);a=p.parse_args()
src=a.source.resolve();z=np.load(a.sequence);dst=a.destination.resolve();dst.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(1);ipctk.set_num_threads(len(os.sched_getaffinity(0)))
root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src);h=np.load(src/'human_parameters.npz');faces=np.asarray(model.faces,dtype=np.int32)
if not np.array_equal(faces,z['faces']) or not np.array_equal(z['frames'],np.arange(len(z['frames']))):raise ValueError('Invalid source sequence')
edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
adj=coo_matrix((np.ones(2*len(edges)),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(z['offsets'][0]),)*2).tocsr()
lap=diags(np.asarray(adj.sum(1)).ravel())-adj;Q=kron(eye(adj.shape[0])+2*lap,eye(3),format='csc');solve=factorized(Q);M=LinearOperator(Q.shape,matvec=solve,dtype=np.float64)
barrier=ipctk.BarrierPotential(.001,1e8);ccd=ipctk.TightInclusionCCD(tolerance=1e-8,max_iterations=1000000,conservative_rescaling=.8)
scene=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));sd=mujoco.MjData(scene);mujoco.mj_kinematics(scene,sd);floor=ground_height(scene,sd);meta=json.loads((src/'retarget_receipt.json').read_text());normal=np.array(meta['camera_to_robotworld_rotation'])[2]*meta['human_to_robot_scale'];origin=meta['camera_position'][2]
rows=[]
selected=[a.frame] if a.frame is not None else range(a.frame_range[0],a.frame_range[1]+1) if a.frame_range else range(1,len(z['frames']))
for frame in selected:
 if not 1<=frame<len(z['frames']):raise ValueError('Invalid endpoint frame')
 params={k:torch.tensor(h['incam_'+k][frame-1:frame+1]) for k in ['body_pose','betas','global_orient','transl']}
 if 'incam_other_pose' in h:model.other_default_pose=torch.tensor(h['incam_other_pose'][frame-1:frame+1])
 with torch.no_grad():base=model(**params).numpy().astype(np.float64)
 endpoints=base+z['offsets'][frame-1:frame+1]
 if a.reverse_solve:endpoints=endpoints[::-1].copy()
 x=endpoints[0].copy();goal=endpoints[1]
 static_vertices,static_faces,static_names=static_box_surface(scene,sd,meta,endpoints)
 count=len(x);full=lambda v:np.vstack([v,static_vertices])
 collision_faces=np.vstack([faces,static_faces+count]).astype(np.int32)
 collision_edges=np.unique(np.sort(np.concatenate([collision_faces[:,[0,1]],collision_faces[:,[1,2]],collision_faces[:,[2,0]]]),axis=1),axis=0)
 mesh=ipctk.CollisionMesh(full(x),collision_edges,collision_faces)
 mesh.can_collide=ipctk.make_static_obstacle_filter(count)
 if any(ipctk.has_intersections(mesh,full(v)) for v in endpoints):raise RuntimeError('Endpoint self/static-box intersection')
 def contacts(v):
  c=ipctk.NormalCollisions();c.build(mesh,full(v),.001);return c
 def energy(v,c):
  delta=(v-goal).ravel();return .5*delta@(Q@delta)+barrier(c,mesh,full(v))
 path=[x.copy()]
 def save_stall(reason):
  # Preserve a compact numerical diagnostic even when no validated playback
  # path exists. These arrays are never exposed as an accepted transition.
  np.savez(dst/f'stalled_transition_{frame:04d}.npz',positions=x,
           target=goal,endpoints=endpoints,faces=faces,source_frames=np.array([frame-1,frame]))
  (dst/'failure.json').write_text(json.dumps(dict(frame=frame,reason=reason,
      target_fraction=float(target_fraction),iteration=iteration,
      remaining_m=float(np.linalg.norm(x-goal,axis=1).max()),
      source=str(src),sequence=str(a.sequence.resolve()),reverse_solve=a.reverse_solve,
      partial_path_not_validated=True),indent=2))
 # Short continuation targets keep avoidance localized instead of allowing
 # different limbs to race toward the final endpoint at different rates.
 initial_fraction=float(ipctk.compute_collision_free_stepsize(mesh,full(x),full(goal),narrow_phase_ccd=ccd))
 # Keep continuation increments below a quarter of the unchanged 2 cm
 # deformation budget. Large fixed increments can force avoidable skin
 # detours even when both source endpoints are already valid.
 continuation_steps=max(8,int(np.ceil(np.linalg.norm(goal-x,axis=1).max()/.005)))
 for target_fraction in ([1.] if initial_fraction>=1-1e-12 else np.linspace(1/continuation_steps,1.,continuation_steps)):
  goal=(1-target_fraction)*endpoints[0]+target_fraction*endpoints[1]
  strength=1e8;barrier=ipctk.BarrierPotential(.001,strength)
  for iteration in range(240):
   direct=float(ipctk.compute_collision_free_stepsize(mesh,full(x),full(goal),narrow_phase_ccd=ccd))
   if direct>=1-1e-12:x=goal.copy();path.append(x.copy());break
   c=contacts(x);gradient=Q@(x-goal).ravel()+barrier.gradient(c,mesh,full(x))[:count*3];H=Q+barrier.hessian(c,mesh,full(x),ipctk.PSDProjectionMethod.CLAMP)[:count*3,:count*3]
   direction,status=cg(H,-gradient,M=M,rtol=1e-8,atol=1e-10,maxiter=300)
   if status or not np.isfinite(direction).all() or np.linalg.norm(H@direction+gradient)>1e-7*max(1.,np.linalg.norm(gradient)):direction=spsolve(H,-gradient)
   step=direction.reshape(-1,3)
   missing=np.maximum(floor+.0001-((x+step)@normal+origin),0);step+=missing[:,None]*normal/np.dot(normal,normal)
   fraction=.99*float(ipctk.compute_collision_free_stepsize(mesh,full(x),full(x+step),narrow_phase_ccd=ccd));before=energy(x,c)
   for backtrack in range(30):
    trial=x+fraction*step
    if energy(trial,contacts(trial))<=before+1e-12:break
    fraction*=.5
   else:
    if strength>1e-6:
     strength/=10;barrier=ipctk.BarrierPotential(.001,strength)
     print('BARRIER_CONTINUATION',frame,target_fraction,strength,flush=True)
     continue
    save_stall('Playback line search stalled')
    raise RuntimeError('Playback line search stalled')
   change=float(np.linalg.norm(trial-x,axis=1).max());x=trial;path.append(x.copy())
   if iteration%10==0:print('PATH',frame,target_fraction,iteration,'remaining',float(np.linalg.norm(x-goal,axis=1).max()),'direct',direct,flush=True)
   # A sub-micron step can still make useful progress near a tight contact.
   # Keep reducing the barrier at that scale, but do not declare the final
   # solve stalled until progress falls below the CCD spatial tolerance.
   # Exact endpoint connection and all independent acceptance gates remain.
   if change<1e-6 and (target_fraction<1 or strength>1e-6 or change<1e-8):
    if target_fraction<1:break
    # The fixed barrier has a nonzero equilibrium offset even when the exact
    # endpoint is collision-free. Reduce only its optimization weight; CCD
    # still checks every proposed segment and the independent final audit.
    if strength>1e-6:
     strength/=10;barrier=ipctk.BarrierPotential(.001,strength)
     print('BARRIER_CONTINUATION',frame,target_fraction,strength,flush=True)
     continue
    save_stall('Playback path stalled before final endpoint')
    raise RuntimeError('Playback path stalled before final endpoint')
  else:
   if target_fraction==1:
    save_stall('Playback connection budget exhausted')
    raise RuntimeError('Playback connection budget exhausted')
 path=np.array(path)
 if a.reverse_solve:
  path=path[::-1].copy();endpoints=endpoints[::-1].copy()
 # Match source-motion progress rather than optimizer arc length: skin
 # avoidance iterations must not advance the underlying skeletal clock.
 direction=(endpoints[1]-endpoints[0]).ravel();denom=float(direction@direction)
 times=np.clip((path-endpoints[0]).reshape(len(path),-1)@direction/max(denom,1e-30),0,1)
 times=np.maximum.accumulate(times);times=(1-1e-3)*times+1e-3*np.linspace(0,1,len(path));times[0]=0;times[-1]=1
 baseline=base[0][None]*(1-times[:,None,None])+base[1][None]*times[:,None,None];offsets=path-baseline;max_offset=float(np.linalg.norm(offsets,axis=-1).max())
 if max_offset>.02:
  np.savez(dst/f'rejected_transition_{frame:04d}.npz',fractions=times,offsets=offsets,source_frames=np.array([frame-1,frame]),faces=faces)
  (dst/'failure.json').write_text(json.dumps(dict(frame=frame,max_offset_m=max_offset,reason='Playback deformation exceeds unchanged 2 cm limit'),indent=2))
  raise RuntimeError('Playback deformation exceeds unchanged 2 cm limit')
 checks=[float(ipctk.compute_collision_free_stepsize(mesh,full(u),full(v),narrow_phase_ccd=ccd)) for u,v in zip(path[:-1],path[1:])]
 if min(checks)<1-1e-12:
  np.savez(dst/f'rejected_ccd_transition_{frame:04d}.npz',positions=path,fractions=times,offsets=offsets,source_frames=np.array([frame-1,frame]),faces=faces)
  (dst/'failure.json').write_text(json.dumps(dict(frame=frame,reason='Independent path CCD audit failed',checks=checks,reverse_solve=a.reverse_solve),indent=2))
  raise RuntimeError('Independent path CCD audit failed')
 if len(path)>2:np.savez(dst/f'transition_{frame:04d}.npz',fractions=times,offsets=offsets,source_frames=np.array([frame-1,frame]),faces=faces)
 row=dict(frame=frame,nodes=len(path),max_offset_m=max_offset,minimum_ccd_fraction=min(checks),endpoints_unchanged=True,scene_checked=False,static_box_ccd_geoms=static_names,moving_objects_and_other_scene_shapes_require_audit=True);rows.append(row)
 (dst/'playback_progress.json').write_text(json.dumps(dict(source=str(src),sequence=str(a.sequence),transitions=rows,candidate_only=True),indent=2));print(json.dumps(row),flush=True)
