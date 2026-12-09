"""Locate exact triangle crossings in a saved stalled endpoint connection.

Pure diagnostic: sampled gaps do not certify continuous clearance and no pose,
surface offset, tolerance, or accepted trajectory is changed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
import mujoco
from repair_demo_rest_surface import intersections,separation
from demo_human_surface import load_surface
from demo_triangle_box import triangle_box_overlap

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('failure',type=Path);p.add_argument('destination',type=Path)
a=p.parse_args();receipt_path=a.failure/'failure.json';receipt=json.loads(receipt_path.read_text())
frame=receipt['frame'];path=a.failure/f'stalled_transition_{frame:04d}.npz';z=np.load(path)
src=Path(receipt['source']);torch.set_num_threads(1)
root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src);weights=model.lbs_weights.detach().cpu().numpy()
faces=z['faces'];x=z['positions'];goal=z['target']
if not np.array_equal(model.faces,faces):raise ValueError('Mismatched surface topology')
if x.shape!=goal.shape or not np.isfinite(x).all() or not np.isfinite(goal).all():raise ValueError('Invalid stalled state')
scene=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));state=mujoco.MjData(scene);mujoco.mj_forward(scene,state)
meta=json.loads((src/'retarget_receipt.json').read_text());rotation=np.array(meta['camera_to_robotworld_rotation'])
origin=np.array(meta['camera_position']);scale=meta['human_to_robot_scale'];boxes=[]
for g in range(scene.ngeom):
    if scene.geom_type[g]!=mujoco.mjtGeom.mjGEOM_BOX:continue
    body=int(scene.geom_bodyid[g]);fixed=True
    while body:
        if scene.body_jntnum[body] or scene.body_mocapid[body]>=0:fixed=False;break
        body=int(scene.body_parentid[body])
    if fixed:boxes.append(g)
rows=[]
for fraction in np.linspace(0,1,9):
    v=x*(1-fraction)+goal*fraction;pairs=intersections(v,faces);groups={};examples=[]
    for first,second in pairs:
        va,vb=faces[first],faces[second]
        ia=int(weights[va].mean(0).argmax());ib=int(weights[vb].mean(0).argmax())
        key=f'{min(ia,ib)}:{max(ia,ib)}';groups[key]=groups.get(key,0)+1
        if len(examples)<12:
            examples.append(dict(faces=[int(first),int(second)],dominant_skin_joints=[ia,ib],
                separation_norm_m=float(np.linalg.norm(separation(v[va],v[vb]))),vertices=[va.tolist(),vb.tolist()]))
    static={};world=v@rotation.T*scale+origin
    for g in boxes:
        local=(world-state.geom_xpos[g])@state.geom_xmat[g].reshape(3,3)
        size=scene.geom_size[g];depth=np.min(size-np.abs(local),axis=1)
        hit=triangle_box_overlap(local[faces],size)
        if hit.any() or (depth>1e-8).any():
            indices=np.unique(faces[hit]);labels,counts=np.unique(weights[indices].argmax(1),return_counts=True)
            static[mujoco.mj_id2name(scene,mujoco.mjtObj.mjOBJ_GEOM,g) or str(g)]=dict(
                intersecting_triangles=int(hit.sum()),maximum_vertex_penetration_m=float(max(0.,depth.max())),
                dominant_skin_joint_vertices={str(int(k)):int(c) for k,c in zip(labels,counts)})
    row=dict(fraction=float(fraction),crossing_pairs=len(pairs),skin_joint_pair_counts=groups,examples=examples,static_box_crossings=static)
    rows.append(row);print('STALLED_CONTACT_SAMPLE',frame,fraction,len(pairs),groups,flush=True)
largest=np.argsort(np.linalg.norm(goal-x,axis=1))[-20:][::-1]
result=dict(frame=frame,reverse_solve=receipt.get('reverse_solve'),source=str(src),
    remaining_max_m=float(np.linalg.norm(goal-x,axis=1).max()),samples=rows,
    largest_residual_vertices=[dict(vertex=int(i),residual_m=float(np.linalg.norm(goal[i]-x[i])),dominant_skin_joint=int(weights[i].argmax())) for i in largest],
    input_sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in [receipt_path,path,src/'human_surface_model.npz',src/'human_surface_settings.json',src/'scene.xml',src/'retarget_receipt.json',Path(__file__)]},
    limitations=['Self and fixed scene boxes only; moving objects and other shapes excluded','Nine diagnostic samples are not a continuous certificate',
                'Skin-joint indices describe surface influence, not a behavioral judgment'],motion_modified=False)
a.destination.mkdir(parents=True,exist_ok=False);(a.destination/'stalled_contact_diagnostic.json').write_text(json.dumps(result,indent=2))
print('STALLED_CONTACT_DIAGNOSTIC_COMPLETE',frame,flush=True)
