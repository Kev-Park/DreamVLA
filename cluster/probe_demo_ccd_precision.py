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
a=p.parse_args();r=json.loads((a.failure/'failure.json').read_text());frame=r['frame']
saved=a.failure/f'stalled_transition_{frame:04d}.npz';z=np.load(saved);src=Path(r['source'])
x,y,faces=z['positions'],z['target'],z['faces'];n=len(x)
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
    (a.destination/'precision_probe.json').write_text(json.dumps(dict(frame=frame,complete=len(rows)==3,
        endpoint_intersections=endpoint_intersections,measurements=rows,static_boxes=names,
        source_motion_modified=False,acceptance_gates_modified=False,
        input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [saved,a.failure/'failure.json',src/'scene.xml',src/'retarget_receipt.json',Path(__file__)]},
        limitations=['Only this saved final connection, not the entire original path','Moving objects and non-box scene geometry excluded']),indent=2))
