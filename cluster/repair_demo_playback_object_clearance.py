"""Correct small intermediate skin/object crossings, preserving both endpoints.

Every corrected node and every adjacent segment must pass self CCD. A separate
scene audit remains mandatory; no viewer promotion happens here.
"""
import argparse,json,os,sys,hashlib
from pathlib import Path
import numpy as np,torch,mujoco,ipctk
from demo_human_surface import load_surface
from demo_cylinder_triangle_projection import cylinder_triangle_step
from demo_static_scene_mesh import conservative_cylinder_dimensions
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('playback',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
src=a.source.resolve();old=a.playback.resolve();dst=a.destination.resolve();dst.mkdir(parents=True,exist_ok=False)
receipt=json.loads((old/'playback_progress.json').read_text());seq=np.load(receipt['sequence']);h=np.load(src/'human_parameters.npz');objects=np.load(src/'object_motion.npz');meta=json.loads((src/'retarget_receipt.json').read_text());R=np.array(meta['camera_to_robotworld_rotation']);scale=meta['human_to_robot_scale'];origin=np.array(meta['camera_position'])
if Path(receipt['source']).resolve()!=src:raise ValueError('Source mismatch')
torch.set_num_threads(1);ipctk.set_num_threads(len(os.sched_getaffinity(0)));root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
human=load_surface(SmplxLite().eval(),src);faces=np.asarray(human.faces,dtype=np.int32)
if not np.array_equal(faces,seq['faces']):raise ValueError('Topology mismatch')
edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0);ccd=ipctk.TightInclusionCCD(tolerance=1e-8,max_iterations=1000000,conservative_rescaling=.8)
m=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));d=mujoco.MjData(m);oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object');geoms=np.flatnonzero((m.geom_bodyid==oid)&(m.geom_contype!=0));rows=[]
for row in receipt['transitions']:
 frame=int(row['frame']);start=frame-1;params={k:torch.tensor(h['incam_'+k][start:frame+1]) for k in ['body_pose','betas','global_orient','transl']}
 if 'incam_other_pose' in h:human.other_default_pose=torch.tensor(h['incam_other_pose'][start:frame+1])
 with torch.no_grad():base=human(**params).numpy().astype(float)
 path=old/f'transition_{frame:04d}.npz'
 if path.exists():saved=np.load(path);times=saved['fractions'];offsets=saved['offsets'].copy()
 else:times=np.array([0.,1.]);offsets=seq['offsets'][start:frame+1].copy()
 vertices=(1-times[:,None,None])*base[0]+times[:,None,None]*base[1]+offsets;original=vertices.copy();mesh=ipctk.CollisionMesh(vertices[0],edges,faces);changed=0
 for index,t in enumerate(times):
  d.mocap_pos[0]=(1-t)*objects['position'][start]+t*objects['position'][frame];qa=objects['quaternion_wxyz'][start];qb=objects['quaternion_wxyz'][frame];qb=qb if qa@qb>=0 else -qb;d.mocap_quat[0]=(1-t)*qa+t*qb;d.mocap_quat[0]/=np.linalg.norm(d.mocap_quat[0]);mujoco.mj_kinematics(m,d)
  x=vertices[index].copy()
  for iteration in range(40):
   world=x@R.T*scale+origin;fixed=world.copy();depth=0.
   for g in geoms:
    rotation=d.geom_xmat[g].reshape(3,3);v=(fixed-d.geom_xpos[g])@rotation;size=m.geom_size[g]
    if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_CYLINDER:
     # Clear the same conservative boundary used by the independent CCD audit.
     # This tightens the repair target; no acceptance tolerance is relaxed.
     size=size.copy();size[:2]=conservative_cylinder_dimensions(size)
     radial=np.linalg.norm(v[:,:2],axis=1);dr=radial-size[0];dz=np.abs(v[:,2])-size[1];inside=(dr<0)&(dz<0);depth=max(depth,float(np.maximum(0,-np.maximum(dr,dz)).max()));side=inside&(dr>=dz);cap=inside&~side
     v[side,:2]*=((size[0]+.0002)/np.maximum(radial[side],1e-12))[:,None];v[cap,2]=np.where(v[cap,2]>=0,1.,-1.)*(size[1]+.0002)
     triangle_step,triangle_hits=cylinder_triangle_step(v,faces,size[0],size[1])
     if triangle_hits:
      depth=max(depth,2e-8);v+=triangle_step;inside|=np.linalg.norm(triangle_step,axis=1)>0
    elif m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
     q=np.abs(v)-size;inside=(q<0).all(1);depth=max(depth,float(np.maximum(0,-q.max(1)).max()));ids=np.flatnonzero(inside);axis=np.argmax(q[inside],axis=1);v[ids,axis]=np.where(v[ids,axis]>=0,1.,-1.)*(size[axis]+.0002)
    else:raise ValueError('Unsupported object primitive')
    fixed[inside]=v[inside]@rotation.T+d.geom_xpos[g]
   if depth<=1e-8:break
   if index in [0,len(times)-1]:raise RuntimeError('Endpoint collision requires endpoint repair')
   step=(fixed-world)@R/scale;fraction=float(ipctk.compute_collision_free_stepsize(mesh,x,x+step,narrow_phase_ccd=ccd));x+=.99*fraction*step
  else:raise RuntimeError('Intermediate object clearance stalled')
  if ipctk.has_intersections(mesh,x):raise RuntimeError('Corrected node self-intersects')
  changed+=int(not np.array_equal(x,vertices[index]));vertices[index]=x
 checks=[float(ipctk.compute_collision_free_stepsize(mesh,u,v,narrow_phase_ccd=ccd)) for u,v in zip(vertices[:-1],vertices[1:])]
 if min(checks)<1-1e-12:raise RuntimeError('Corrected adjacent path failed self CCD')
 offsets=vertices-((1-times[:,None,None])*base[0]+times[:,None,None]*base[1]);maximum=float(np.linalg.norm(offsets,axis=-1).max())
 if maximum>.02:raise RuntimeError('Unchanged 2 cm surface limit exceeded')
 if not np.array_equal(vertices[[0,-1]],original[[0,-1]]):raise RuntimeError('Endpoints changed')
 if len(times)>2:np.savez(dst/f'transition_{frame:04d}.npz',fractions=times,offsets=offsets,source_frames=np.array([start,frame]),faces=faces)
 rows.append(dict(row,corrected_object_nodes=changed,max_offset_m=maximum,minimum_ccd_fraction=min(checks),scene_checked=False))
 (dst/'playback_progress.json').write_text(json.dumps(dict(source=str(src),sequence=receipt['sequence'],transitions=rows,candidate_only=True,corrected_from=str(old)),indent=2));print('PLAYBACK_OBJECT',frame,changed,flush=True)

parametric=old/'parametric_transition.npz'
if parametric.exists():
 poses=np.load(parametric)
 if len(rows)!=1:raise ValueError('Single parametric archive requires one transition')
 frame=int(rows[0]['frame']);saved=np.load(dst/f'transition_{frame:04d}.npz')
 if not np.array_equal(poses['source_frames'],[frame-1,frame]) or not np.array_equal(poses['fractions'],saved['fractions']):raise ValueError('Parametric timeline mismatch')
 keys={coord+'_'+field for coord in ['incam','global'] for field in ['body_pose','other_pose','global_orient','transl','betas']}
 if set(poses.files)!=keys|{'source_frames','fractions'}:raise ValueError('Unknown parametric schema')
 for key in keys:
  if not np.isfinite(poses[key]).all() or not np.array_equal(poses[key][[0,-1]],h[key][frame-1:frame+1]):raise ValueError('Parametric endpoint mismatch')
 (dst/parametric.name).symlink_to(parametric.resolve())
 (dst/'parametric_preservation.json').write_text(json.dumps(dict(source=str(parametric),sha256=hashlib.sha256(parametric.read_bytes()).hexdigest(),parametric_poses_unchanged=True,intermediate_surface_offsets_modified=True,independent_collision_and_contact_audits_required=True),indent=2))
