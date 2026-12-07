"""Repair cylinder/skin triangle crossings in saved human endpoint surfaces.

Skeletal motion is fixed. Each step retains self/static-box CCD and the
existing 2 cm skin bound. Inter-frame playback must subsequently be checked.
"""
import argparse,json,os,sys
from pathlib import Path
import numpy as np,torch,mujoco,ipctk
from demo_human_surface import load_surface
from demo_static_scene_mesh import static_box_surface
from demo_cylinder_triangle_projection import cylinder_triangle_step
from demo_triangle_cylinder import triangle_cylinder_overlap

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('sequence',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();z=np.load(a.sequence);h=np.load(src/'human_parameters.npz');obj=np.load(src/'object_motion.npz');meta=json.loads((src/'retarget_receipt.json').read_text());R=np.array(meta['camera_to_robotworld_rotation']);scale=meta['human_to_robot_scale'];origin=np.array(meta['camera_position'])
dst.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);ipctk.set_num_threads(len(os.sched_getaffinity(0)));root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src);faces=np.asarray(model.faces,dtype=np.int32);offsets=z['offsets'].copy()
if not np.array_equal(faces,z['faces']) or not np.array_equal(z['frames'],np.arange(len(h['incam_body_pose']))):raise ValueError('Complete matching endpoint sequence required')
m=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));d=mujoco.MjData(m);oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object');geoms=np.flatnonzero((m.geom_bodyid==oid)&(m.geom_contype!=0))
if any(m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_CYLINDER for g in geoms):raise ValueError('Cylinder-only object required')
ccd=ipctk.TightInclusionCCD(tolerance=1e-8,max_iterations=1000000,conservative_rescaling=.8);rows=[]
for f in z['frames']:
    f=int(f);model.other_default_pose=torch.tensor(h['incam_other_pose'][f:f+1])
    with torch.no_grad():base=model(**{k:torch.tensor(h['incam_'+k][f:f+1]) for k in ['body_pose','betas','global_orient','transl']})[0].numpy().astype(float)
    x=base+offsets[f];initial=x.copy();d.mocap_pos[0]=obj['position'][f];d.mocap_quat[0]=obj['quaternion_wxyz'][f];mujoco.mj_kinematics(m,d)
    def hits(surface):
        world=surface@R.T*scale+origin
        return sum(int(triangle_cylinder_overlap(((world-d.geom_xpos[g])@d.geom_xmat[g].reshape(3,3))[faces],m.geom_size[g,0],m.geom_size[g,1]).sum()) for g in geoms)
    before=hits(x);iterations=0
    if before:
        static,sfaces,names=static_box_surface(m,d,meta,np.stack([x,x]));count=len(x);full=lambda v:np.vstack([v,static]);ff=np.vstack([faces,sfaces+count]).astype(np.int32);edges=np.unique(np.sort(np.concatenate([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]),axis=1),axis=0);mesh=ipctk.CollisionMesh(full(x),edges,ff);mesh.can_collide=ipctk.make_static_obstacle_filter(count)
        if ipctk.has_intersections(mesh,full(x)):raise RuntimeError(f'Existing self/static intersection at endpoint {f}')
        for iterations in range(100):
            world=x@R.T*scale+origin;fixed=world.copy()
            for g in geoms:
                rotation=d.geom_xmat[g].reshape(3,3);v=(fixed-d.geom_xpos[g])@rotation;move,_=cylinder_triangle_step(v,faces,m.geom_size[g,0],m.geom_size[g,1]);fixed+=(move@rotation.T)
            step=(fixed-world)@R/scale
            fraction=float(ipctk.compute_collision_free_stepsize(mesh,full(x),full(x+step),narrow_phase_ccd=ccd));x+=.99*fraction*step
            if np.linalg.norm(x-base,axis=1).max()>.02:raise RuntimeError(f'Unchanged skin limit exceeded at endpoint {f}')
            if hits(x)==0:break
        else:raise RuntimeError(f'Cylinder clearance stalled at endpoint {f}; preserved progress')
        if ipctk.has_intersections(mesh,full(x)):raise RuntimeError(f'Corrected endpoint {f} failed self/static audit')
        offsets[f]=(x-base).astype(offsets.dtype)
        # Stored float32 offsets must pass too, not just the float64 iterate.
        if hits(base+offsets[f]):raise RuntimeError(f'Storage rounding reintroduced cylinder crossing at {f}')
    rows.append(dict(frame=f,triangle_crossings_before=before,triangle_crossings_after=0,iterations=iterations,maximum_change_m=float(np.linalg.norm(x-initial,axis=1).max())))
    if before or f%20==0:print('CYLINDER_ENDPOINT',rows[-1],flush=True)
    np.savez(dst/'surface_sequence_progress.npz',frames=z['frames'],offsets=offsets,faces=faces)
    (dst/'cylinder_endpoint_progress.json').write_text(json.dumps(dict(source=str(src),input_sequence=str(a.sequence.resolve()),complete=False,checked_frames=rows,playback_requires_reaudit=True),indent=2))
(dst/'cylinder_endpoint_progress.json').write_text(json.dumps(dict(source=str(src),input_sequence=str(a.sequence.resolve()),complete=True,checked_frames=rows,playback_requires_reaudit=True),indent=2));print('CYLINDER_ENDPOINTS_COMPLETE',flush=True)
