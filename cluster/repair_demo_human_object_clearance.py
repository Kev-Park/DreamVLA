"""Bounded skin/object clearance pass, retaining skeleton and IPC self checks.

Outputs remain candidates: a full independent scene audit is required.
"""
import argparse,json,os,sys
from pathlib import Path
import numpy as np,torch,mujoco,ipctk
from scipy.sparse import coo_matrix,diags
from demo_human_surface import load_surface
from repair_demo_rest_surface import intersections
from fit_demo_dreamcontrol_hands import belongs
from demo_triangle_box import triangle_box_overlap

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('sequence',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();dst.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(1);ipctk.set_num_threads(len(os.sched_getaffinity(0)))
root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src);h=np.load(src/'human_parameters.npz');sequence=np.load(a.sequence.resolve())
faces=np.asarray(model.faces,dtype=np.int32)
if not np.array_equal(sequence['faces'],faces):raise ValueError('Surface topology mismatch')
offsets=sequence['offsets'].copy();frames=sequence['frames'].copy()
meta=json.loads((src/'retarget_receipt.json').read_text());R=np.array(meta['camera_to_robotworld_rotation']);scale=meta['human_to_robot_scale'];origin=np.array(meta['camera_position'])
m=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));d=mujoco.MjData(m);obj=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object');geoms=np.flatnonzero((m.geom_bodyid==obj)&(m.geom_contype!=0));o=np.load(src/'object_motion.npz')
pelvis=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'pelvis')
# Include the analytic table/apron/floor solids. All other scene geometry
# remains covered by the mandatory independent scene audit.
geoms=[g for g in range(m.ngeom) if m.geom_contype[g] and not belongs(m,int(m.geom_bodyid[g]),pelvis) and m.geom_type[g] in [mujoco.mjtGeom.mjGEOM_BOX,mujoco.mjtGeom.mjGEOM_CYLINDER,mujoco.mjtGeom.mjGEOM_PLANE]]
edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
adj=coo_matrix((np.ones(2*len(edges)),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(offsets.shape[1],)*2).tocsr()
average=diags(1/np.maximum(1,np.asarray(adj.sum(1)).ravel()))@adj
ccd=ipctk.TightInclusionCCD(tolerance=1e-6,max_iterations=100000,conservative_rescaling=.8)
rows=[]
for index,f in enumerate(frames):
 params={k:torch.tensor(h['incam_'+k][f:f+1]) for k in ['body_pose','betas','global_orient','transl']}
 if 'incam_other_pose' in h:model.other_default_pose=torch.tensor(h['incam_other_pose'][f:f+1])
 with torch.no_grad():reference=model(**params).numpy()[0].astype(float)
 x=reference+offsets[index];mesh=None;changed=False
 d.mocap_pos[0]=o['position'][f];d.mocap_quat[0]=o['quaternion_wxyz'][f];mujoco.mj_kinematics(m,d)
 for iteration in range(120):
  world=x@R.T*scale+origin;corrected=world.copy();depth=0.
  for g in geoms:
   rot=d.geom_xmat[g].reshape(3,3);local=(corrected-d.geom_xpos[g])@rot;size=m.geom_size[g]
   if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_CYLINDER:
    radial=np.linalg.norm(local[:,:2],axis=1);dr=radial-size[0];dz=np.abs(local[:,2])-size[1];inside=(dr<0)&(dz<0);depth=max(depth,float(np.maximum(0,-np.maximum(dr,dz)).max()))
    side=inside&(dr>=dz);cap=inside&~side
    local[side,:2]*=((size[0]+.0002)/np.maximum(radial[side],1e-12))[:,None]
    local[cap,2]=np.where(local[cap,2]>=0,1.,-1.)*(size[1]+.0002)
   elif m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
    q=np.abs(local)-size;inside=(q<0).all(1);depth=max(depth,float(np.maximum(0,-q.max(1)).max()))
    rows_inside=np.flatnonzero(inside);axis=np.argmax(q[inside],axis=1)
    local[rows_inside,axis]=np.where(local[rows_inside,axis]>=0,1.,-1.)*(size[axis]+.0002)
   elif m.geom_type[g]==mujoco.mjtGeom.mjGEOM_PLANE:
    inside=local[:,2]<0;depth=max(depth,float(np.maximum(0,-local[:,2]).max()));local[inside,2]=.0002
   else:raise ValueError('Unsupported analytic clearance solid')
   corrected[inside]=local[inside]@rot.T+d.geom_xpos[g]
   if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
    # Vertices outside a box can still leave a triangle cutting its corner.
    # Move the entire crossing triangle beyond one face; self CCD below
    # guards the resulting patch motion just as for vertex projections.
    hits=np.flatnonzero(triangle_box_overlap(local[faces],size))
    for face_id in hits:
     ids=faces[face_id];tri=local[ids]
     positive=size-tri.min(0)+.0002;negative=size+tri.max(0)+.0002
     candidates=np.r_[positive,negative];axis=int(candidates.argmin());distance=float(candidates[axis])
     if distance<=0:continue
     depth=max(depth,distance-.0002)
     local[ids,axis%3]+=distance*(1 if axis<3 else -1)
     corrected[ids]=local[ids]@rot.T+d.geom_xpos[g]
  if depth<=1e-8:break
  if mesh is None:
   mesh=ipctk.CollisionMesh(x,edges,faces)
   if ipctk.has_intersections(mesh,x):raise RuntimeError('Input skin intersects itself')
  step=(corrected-world)@R/scale
  # Move a small neighboring patch with an interior vertex instead of
  # pinching an isolated triangle through its own finger surface. Every
  # resulting step still goes through CCD and the same deformation limit.
  neighbor=average@step;step+=.5*neighbor+.25*(average@neighbor)
  fraction=float(ipctk.compute_collision_free_stepsize(mesh,x,x+step,narrow_phase_ccd=ccd))*.99
  if fraction<1e-4:
   # A touching finger patch can block a local projection. A submillimetre
   # rigid translation preserves every self separation and lets the outer
   # scene-projection loop recheck all solids, including the floor.
   raw=(corrected-world)@R/scale;shift=raw[np.linalg.norm(raw,axis=1).argmax()]
   if np.linalg.norm(shift)*scale<.001:
    step=np.broadcast_to(shift,x.shape).copy()
    fraction=float(ipctk.compute_collision_free_stepsize(mesh,x,x+step,narrow_phase_ccd=ccd))*.99
    print('RIGID_CLEARANCE_RETRY',int(f),iteration,float(np.linalg.norm(shift)*scale),fraction,flush=True)
  if iteration%10==0:print('SCENE_CLEARANCE_STEP',int(f),iteration,depth,fraction,flush=True)
  x=x+step*min(1.,fraction);changed=True
 else:
  np.savez(dst/'failed_surface.npz',positions=x,source_frame=f)
  (dst/'repair_failure.json').write_text(json.dumps(dict(frame=int(f),penetration_m=depth,reason='Analytic scene clearance did not converge'),indent=2))
  raise RuntimeError(f'Object clearance did not converge at frame {f}')
 if changed and (ipctk.has_intersections(mesh,x) or len(intersections(x,faces))):raise RuntimeError('Self-intersection after object clearance')
 error=float(np.linalg.norm(x-reference,axis=1).max())
 if error>.02:raise RuntimeError(f'Frame {f} exceeds unchanged 2 cm deformation limit')
 offsets[index]=(x-reference).astype(np.float32)
 rows.append(dict(frame=int(f),changed=changed,iterations=iteration,object_penetration_m=depth,max_surface_offset_m=error))
 if changed or index%40==0:print(json.dumps(rows[-1]),flush=True)
 np.savez(dst/'surface_sequence_progress.npz',frames=frames[:index+1],offsets=offsets[:index+1],faces=faces)
(dst/'object_clearance_audit.json').write_text(json.dumps(dict(source=str(src),input_sequence=str(a.sequence),candidate_only=True,original_pose_preserved=True,frames=rows,full_scene_audit_required=True),indent=2))
print('OBJECT_CLEARANCE_COMPLETE',flush=True)
