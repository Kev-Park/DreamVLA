"""Test a bounded local waypoint across a saved stalled connection.

Does not resume or certify the full failed trajectory. Both sides of a proposed
waypoint must pass the existing tight CCD against self and nearby static boxes.
Moving objects and broader scene geometry require separate checks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import os
import numpy as np
import mujoco
import ipctk
from repair_demo_rest_surface import intersections,separation
from demo_static_scene_mesh import static_box_surface

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('failure',type=Path);p.add_argument('destination',type=Path)
a=p.parse_args();receipt=json.loads((a.failure/'failure.json').read_text());frame=receipt['frame']
path=a.failure/f'stalled_transition_{frame:04d}.npz';z=np.load(path);src=Path(receipt['source'])
x,goal,faces=z['positions'],z['target'],z['faces'];n=len(x)
scene=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));sd=mujoco.MjData(scene);mujoco.mj_kinematics(scene,sd)
meta=json.loads((src/'retarget_receipt.json').read_text())
sv,sf,names=static_box_surface(scene,sd,meta,np.array([x,goal]))
full=lambda v:np.vstack([v,sv]);ff=np.vstack([faces,sf+n]).astype(np.int32)
edges=np.unique(np.sort(np.concatenate([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]),axis=1),axis=0)
ipctk.set_num_threads(len(os.sched_getaffinity(0)))
mesh=ipctk.CollisionMesh(full(x),edges,ff);mesh.can_collide=ipctk.make_static_obstacle_filter(n)
ccd=ipctk.TightInclusionCCD(tolerance=1e-8,max_iterations=1000000,conservative_rescaling=.8)
if any(ipctk.has_intersections(mesh,full(v)) for v in [x,goal]):raise ValueError('Stalled connection endpoint intersects')
a.destination.mkdir(parents=True,exist_ok=False);rows=[]
for t in [.25,.5,.75]:
    original=(1-t)*x+t*goal;v=original.copy();reason=None
    for iteration in range(100):
        pairs=intersections(v,faces)
        if not len(pairs):break
        shift=np.zeros_like(v);count=np.zeros(n)
        for first,second in pairs:
            delta=separation(v[faces[first]],v[faces[second]])
            shift[faces[first]]+=delta*.55;shift[faces[second]]-=delta*.55
            count[faces[first]]+=1;count[faces[second]]+=1
        v+=shift/np.maximum(count,1)[:,None]
        if np.linalg.norm(v-original,axis=1).max()>.001:
            reason='Unchanged 1 mm local-correction bound exceeded';break
    else:reason='Local correction did not converge'
    fractions=[]
    if reason is None:
        if ipctk.has_intersections(mesh,full(v)):reason='Waypoint intersects self/static geometry'
        else:
            fractions=[float(ipctk.compute_collision_free_stepsize(mesh,full(u),full(w),narrow_phase_ccd=ccd)) for u,w in [(x,v),(v,goal)]]
            if min(fractions)<1-1e-12:reason='A connecting segment fails continuous clearance'
    passed=reason is None
    row=dict(fraction=t,passed=passed,reason=reason,ccd_fractions=fractions,maximum_local_change_m=float(np.linalg.norm(v-original,axis=1).max()))
    rows.append(row)
    if passed:np.savez(a.destination/f'bridge_{t:.2f}.npz',positions=np.array([x,v,goal]),faces=faces,source_frames=z['source_frames'])
    print('STALLED_BRIDGE',frame,json.dumps(row),flush=True)
result=dict(frame=frame,complete=True,any_bridge_passed=any(x['passed'] for x in rows),candidates=rows,
    static_boxes=names,source=str(src),original_failure=str(a.failure.resolve()),
    input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [path,a.failure/'failure.json',src/'scene.xml',src/'retarget_receipt.json']},
    full_trajectory_certified=False,source_motion_modified=False,moving_objects_checked=False)
(a.destination/'bridge_probe.json').write_text(json.dumps(result,indent=2))
