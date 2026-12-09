"""Check continuous skin/object clearance for fixed-orientation object translation.

Uses conservative closed object solids. Rotation is explicitly uncertified;
no source motion or geometry is changed. Static room checks remain separate.
"""
import argparse,json,os,sys,hashlib
from pathlib import Path
import numpy as np,torch,mujoco,ipctk
from demo_human_surface import load_surface
from demo_static_scene_mesh import held_object_surface
from demo_playback_deformation import validate_deformation

p=argparse.ArgumentParser();p.add_argument('playback',type=Path);a=p.parse_args()
folder=a.playback.resolve();report=json.loads((folder/'playback_progress.json').read_text())
src=Path(report['source']);sequence=np.load(report['sequence']);h=np.load(src/'human_parameters.npz')
torch.set_num_threads(1);ipctk.set_num_threads(len(os.sched_getaffinity(0)))
root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src);faces=np.asarray(model.faces,dtype=np.int32)
if not np.array_equal(faces,sequence['faces']):raise ValueError('Surface topology mismatch')
scene=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));sd=mujoco.MjData(scene);mujoco.mj_kinematics(scene,sd)
meta=json.loads((src/'retarget_receipt.json').read_text())
ccd=ipctk.TightInclusionCCD(tolerance=1e-8,max_iterations=1000000,conservative_rescaling=.8)
objects=np.load(src/'object_motion.npz')
rows=[]
input_paths=[src/'scene.xml',src/'object_motion.npz',src/'human_parameters.npz',src/'retarget_receipt.json',Path(report['sequence']),folder/'playback_progress.json',Path(__file__)]
input_paths += [q for q in [src/'human_surface_model.npz',src/'human_surface_settings.json',Path(__file__).with_name('demo_static_scene_mesh.py')] if q.exists()]
input_sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in input_paths}
for entry in report['transitions']:
    frame=entry['frame'];params={k:torch.tensor(h['incam_'+k][frame-1:frame+1]) for k in ['body_pose','betas','global_orient','transl']}
    model.other_default_pose=torch.tensor(h['incam_other_pose'][frame-1:frame+1])
    with torch.no_grad():base=model(**params).numpy().astype(np.float64)
    saved=folder/f'transition_{frame:04d}.npz'
    if saved.exists():
        z=np.load(saved);times=z['fractions'];offsets=z['offsets']
        if not np.array_equal(z['faces'],faces) or not np.array_equal(z['source_frames'],[frame-1,frame]):raise ValueError('Playback identity mismatch')
    else:
        if entry['nodes']!=2:raise ValueError('Missing saved transition')
        times=np.array([0.,1.]);offsets=sequence['offsets'][frame-1:frame+1]
    if times[0]!=0 or times[-1]!=1 or np.any(np.diff(times)<=0):raise ValueError('Invalid playback time')
    if len(times)!=entry['nodes']:raise ValueError('Invalid playback node count')
    deformation=validate_deformation(src,folder,frame,times,offsets,base,model)
    for extra in [folder/'parametric_transition.npz',Path(__file__).with_name('demo_playback_deformation.py')]:
        if extra.exists():input_sha256[str(extra)]=hashlib.sha256(extra.read_bytes()).hexdigest()
    if not np.allclose(offsets[[0,-1]],sequence['offsets'][frame-1:frame+1],atol=1e-7,rtol=0):raise ValueError('Changed endpoints')
    if saved.exists():input_sha256[str(saved)]=hashlib.sha256(saved.read_bytes()).hexdigest()
    path=base[0][None]*(1-times[:,None,None])+base[1][None]*times[:,None,None]+offsets
    qa,qb=objects['quaternion_wxyz'][frame-1:frame+1]
    if not (np.array_equal(qa,qb) or np.array_equal(qa,-qb)):
        raise ValueError('Object rotation is not certified by this translation-only auditor')
    sd.mocap_pos[0]=objects['position'][frame-1];sd.mocap_quat[0]=qa;mujoco.mj_kinematics(scene,sd)
    obstacle,sfaces,names=held_object_surface(scene,sd,meta)
    translation=(objects['position'][frame]-objects['position'][frame-1])@np.asarray(meta['camera_to_robotworld_rotation'])/meta['human_to_robot_scale']
    moving=obstacle[None]+times[:,None,None]*translation
    count=len(base[0]);combined=np.concatenate([path,moving],axis=1);ff=np.vstack([faces,sfaces+count]).astype(np.int32)
    edges=np.unique(np.sort(np.concatenate([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]),axis=1),axis=0)
    mesh=ipctk.CollisionMesh(combined[0],edges,ff);mesh.can_collide=ipctk.make_static_obstacle_filter(count)
    endpoint_bad=any(ipctk.has_intersections(mesh,v) for v in combined[[0,-1]])
    worst=1.;failed_segment=None
    if not endpoint_bad:
        for i,(u,v) in enumerate(zip(combined[:-1],combined[1:])):
            fraction=float(ipctk.compute_collision_free_stepsize(mesh,u,v,narrow_phase_ccd=ccd));worst=min(worst,fraction)
            if fraction<1-1e-12:failed_segment=i;break
    row=dict(frame=frame,passed=not endpoint_bad and failed_segment is None,endpoint_intersection=endpoint_bad,minimum_ccd_fraction=worst,first_failed_segment=failed_segment,object_geoms=names,nodes=len(path))
    row['deformation']=deformation;rows.append(row)
    result=dict(complete=False,source=str(src),scope='Self and conservative object box/cylinder solids under linear translation; object rotation unsupported; room excluded',input_sha256=input_sha256,cylinder_envelope='128-sided circumscribed with 1 micrometer padding',transitions=rows)
    (folder/'object_translation_ccd_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(row),flush=True)
result.update(complete=True,passed=all(r['passed'] for r in rows),failed_frames=[r['frame'] for r in rows if not r['passed']])
(folder/'object_translation_ccd_audit.json').write_text(json.dumps(result,indent=2))
print('OBJECT_TRANSLATION_CCD_COMPLETE',result['passed'],result['failed_frames'],flush=True)
