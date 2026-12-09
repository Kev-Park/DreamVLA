"""Compare tighter CCD tolerances on immutable stalled connection diagnostics.

No motion or acceptance gate is changed. This tests self and static boxes only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import mujoco
import ipctk
from demo_static_scene_mesh import static_box_surface

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('failure',type=Path);p.add_argument('destination',type=Path)
p.add_argument('--snapshot-frame',type=int)
p.add_argument('--playback-segment',type=int)
a=p.parse_args()
if a.playback_segment is not None:
    if a.snapshot_frame is None:raise ValueError('Specify the playback frame with --snapshot-frame')
    import sys,torch
    from demo_human_surface import load_surface
    a.failure=a.failure.resolve();a.destination=a.destination.resolve()
    receipt=a.failure/'playback_progress.json';r=json.loads(receipt.read_text());frame=a.snapshot_frame
    if frame not in [row['frame'] for row in r['transitions']]:raise ValueError('Frame absent from playback')
    saved=a.failure/f'transition_{frame:04d}.npz';z=np.load(saved);h=np.load(Path(r['source'])/'human_parameters.npz')
    root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root));torch.set_num_threads(1)
    from hmr4d.utils.body_model.smplx_lite import SmplxLite
    model=load_surface(SmplxLite().eval(),Path(r['source']));model.other_default_pose=torch.tensor(h['incam_other_pose'][frame-1:frame+1])
    with torch.no_grad():base=model(**{k:torch.tensor(h['incam_'+k][frame-1:frame+1]) for k in ['body_pose','betas','global_orient','transl']}).numpy().astype(float)
    i=a.playback_segment
    if not 0<=i<len(z['fractions'])-1:raise ValueError('Invalid playback segment')
    t=z['fractions'][i:i+2];x,y=(1-t[:,None,None])*base[0]+t[:,None,None]*base[1]+z['offsets'][i:i+2];faces=z['faces']
elif a.snapshot_frame is None:
    receipt=a.failure/'failure.json';r=json.loads(receipt.read_text());frame=r['frame']
    saved=a.failure/f'stalled_transition_{frame:04d}.npz';z=np.load(saved)
    x,y,faces=z['positions'],z['target'],z['faces']
else:
    receipt=a.failure/'snapshot_receipt.json';r=json.loads(receipt.read_text());frame=a.snapshot_frame
    if frame not in r['frames']:raise ValueError('Frame absent from snapshot receipt')
    saved=a.failure/f'transition_{frame:04d}.npz';z=np.load(saved)
    if not np.array_equal(z['source_frames'],[frame-1,frame]):raise ValueError('Snapshot identity mismatch')
    x,y=z['positions'];faces=z['faces']
src=Path(r['source']);n=len(x)
scene=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));sd=mujoco.MjData(scene);mujoco.mj_kinematics(scene,sd)
meta=json.loads((src/'retarget_receipt.json').read_text());sv,sf,names=static_box_surface(scene,sd,meta,np.array([x,y]))
ff=np.vstack([faces,sf+n]).astype(np.int32);u=np.vstack([x,sv]);v=np.vstack([y,sv])
edges=np.unique(np.sort(np.concatenate([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]),axis=1),axis=0)
ipctk.set_num_threads(len(os.sched_getaffinity(0)))
mesh=ipctk.CollisionMesh(u,edges,ff);mesh.can_collide=ipctk.make_static_obstacle_filter(n)
endpoint_intersections=[bool(ipctk.has_intersections(mesh,q)) for q in [u,v]]
rows=[];a.destination.mkdir(parents=True,exist_ok=False)
for tolerance in [1e-8,1e-10,1e-12]:
    ccd=ipctk.TightInclusionCCD(tolerance=tolerance,max_iterations=1000000,conservative_rescaling=.8)
    fraction=float(ipctk.compute_collision_free_stepsize(mesh,u,v,narrow_phase_ccd=ccd))
    row=dict(tolerance=tolerance,collision_free_fraction=fraction);rows.append(row)
    print('CCD_PRECISION',frame,json.dumps(row),flush=True)
    (a.destination/'precision_probe.json').write_text(json.dumps(dict(frame=frame,playback_segment=a.playback_segment,complete=len(rows)==3,
        endpoint_intersections=endpoint_intersections,measurements=rows,static_boxes=names,
        source_motion_modified=False,acceptance_gates_modified=False,
        input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [saved,receipt,src/'scene.xml',src/'retarget_receipt.json',Path(__file__)]},
        limitations=['Only this saved final connection, not the entire original path','Moving objects and non-box scene geometry excluded']),indent=2))

# Ask the same narrow-phase implementation which features block the step.
# This includes edge/coplanar cases excluded by the separate triangle-crossing
# diagnostic; it does not waive any candidate or change collision filtering.
candidates=ipctk.Candidates();candidates.build(mesh,u,v)
ccd=ipctk.TightInclusionCCD(tolerance=1e-8,max_iterations=1000000,conservative_rescaling=.8)
blockers=[];counts={}
for kind in ['vv_candidates','ev_candidates','ee_candidates','fv_candidates','pv_candidates']:
    group=getattr(candidates,kind);counts[kind]=len(group)
    print('CCD_CANDIDATE_COUNT',frame,kind,len(group),flush=True)
    for candidate in group:
        hit,toi=candidate.ccd(candidate.dof(u,edges,ff),candidate.dof(v,edges,ff),narrow_phase_ccd=ccd)
        if not hit:continue
        ids=[int(i) for i in candidate.vertex_ids(edges,ff) if i>=0]
        blockers.append(dict(kind=kind,time_of_impact=float(toi),vertex_ids=ids,
            geometry=['human_surface' if i<n else names[(i-n)//8] for i in ids],
            start_positions=u[ids].tolist(),end_positions=v[ids].tolist(),
            start_distance_raw=float(candidate.compute_distance(u,edges,ff)),
            end_distance_raw=float(candidate.compute_distance(v,edges,ff))))
blockers.sort(key=lambda row:row['time_of_impact'])
samples=[dict(fraction=float(t),ipc_intersection=bool(ipctk.has_intersections(mesh,(1-t)*u+t*v))) for t in [0.,1e-6,.001,.125,.5,.875,1.]]
(a.destination/'blocking_features.json').write_text(json.dumps(dict(frame=frame,complete=True,
    candidate_counts=counts,blocking_count=len(blockers),earliest_blockers=blockers[:30],
    sampled_ipc_intersections=samples,motion_modified=False,
    limitations=['Full stalled connection only; does not certify the full trajectory','Raw distance values follow the installed IPC API convention']),indent=2))
print('CCD_BLOCKING_FEATURES_COMPLETE',frame,len(blockers),flush=True)
