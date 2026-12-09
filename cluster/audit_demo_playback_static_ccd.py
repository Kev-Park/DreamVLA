"""Independently check saved skin playback against nearby static scene boxes.

No motion is changed. Moving objects and non-box surfaces require other audits.
Reports failures per transition so validated work need not be refitted blindly.
"""
import argparse,json,os,sys,hashlib
from pathlib import Path
import numpy as np,torch,mujoco,ipctk
from demo_human_surface import load_surface
from demo_static_scene_mesh import static_box_surface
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
rows=[]
input_paths=[src/name for name in ['scene.xml','human_parameters.npz','retarget_receipt.json','human_surface_model.npz','human_surface_settings.json']]
input_paths += [Path(report['sequence']),folder/'playback_progress.json',Path(__file__),Path(__file__).with_name('demo_static_scene_mesh.py'),Path(__file__).with_name('demo_playback_deformation.py')]
input_sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in input_paths if q.exists()}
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
    deformation=validate_deformation(src,folder,frame,times,offsets,base,model)
    for extra in [saved,folder/'parametric_transition.npz']:
        if extra.exists():input_sha256[str(extra)]=hashlib.sha256(extra.read_bytes()).hexdigest()
    path=base[0][None]*(1-times[:,None,None])+base[1][None]*times[:,None,None]+offsets
    static,sfaces,names=static_box_surface(scene,sd,meta,path[[0,-1]])
    count=len(base[0]);full=lambda v:np.vstack([v,static]);ff=np.vstack([faces,sfaces+count]).astype(np.int32)
    edges=np.unique(np.sort(np.concatenate([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]),axis=1),axis=0)
    mesh=ipctk.CollisionMesh(full(path[0]),edges,ff);mesh.can_collide=ipctk.make_static_obstacle_filter(count)
    endpoint_bad=any(ipctk.has_intersections(mesh,full(v)) for v in path[[0,-1]])
    worst=1.;failed_segment=None
    if not endpoint_bad:
        for i,(u,v) in enumerate(zip(path[:-1],path[1:])):
            fraction=float(ipctk.compute_collision_free_stepsize(mesh,full(u),full(v),narrow_phase_ccd=ccd));worst=min(worst,fraction)
            if fraction<1-1e-12:failed_segment=i;break
    row=dict(frame=frame,passed=not endpoint_bad and failed_segment is None,endpoint_intersection=endpoint_bad,minimum_ccd_fraction=worst,first_failed_segment=failed_segment,static_boxes=names,nodes=len(path))
    row['deformation']=deformation;rows.append(row)
    result=dict(complete=False,source=str(src),scope='Self and nearby static boxes only; moving objects/non-box surfaces excluded',transitions=rows,input_sha256=input_sha256)
    (folder/'static_box_ccd_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(row),flush=True)
result.update(complete=True,passed=all(r['passed'] for r in rows),failed_frames=[r['frame'] for r in rows if not r['passed']])
(folder/'static_box_ccd_audit.json').write_text(json.dumps(result,indent=2))
print('STATIC_BOX_CCD_COMPLETE',result['passed'],result['failed_frames'],flush=True)
