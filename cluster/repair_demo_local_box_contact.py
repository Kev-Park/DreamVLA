"""Bounded single-frame skin correction for independently detected box overlap.

Skeleton and hand articulation are unchanged. All independent scene, self and
contact audits must pass afterward; temporal consistency remains unproven.
"""
import argparse,json
from pathlib import Path
import mujoco
import numpy as np
from demo_triangle_box import triangle_box_overlap

p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('correction',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
meta=json.loads((a.scene/'retarget_receipt.json').read_text());R=np.array(meta['camera_to_robotworld_rotation']);scale=meta['human_to_robot_scale'];C=np.array(meta['camera_position'])
data=dict(np.load(a.correction));v=data['reference_vertices']+data['offset'];initial=v.copy();faces=data['faces']
model=mujoco.MjModel.from_xml_path(str(a.scene/'scene.xml'));state=mujoco.MjData(model);mujoco.mj_forward(model,state)
audit=json.loads((a.correction.parent/'human_scene_mesh_audit.json').read_text())
names=set(audit['triangle_box_interior_overlaps']);changes=[]
for name in sorted(names):
    g=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name)
    if g<0 or model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_BOX:raise ValueError('Not a box')
    # Static-only repair; articulated or moved collision geometry is excluded.
    body=int(model.geom_bodyid[g])
    while body:
        if model.body_jntnum[body] or model.body_mocapid[body]>=0:
            raise ValueError('Only fixed static boxes supported')
        body=int(model.body_parentid[body])
    rotation=state.geom_xmat[g].reshape(3,3);center=state.geom_xpos[g];size=model.geom_size[g]
    for iteration in range(12):
        local=(v@R.T*scale+C-center)@rotation
        hit=triangle_box_overlap(local[faces],size)
        if not hit.any():break
        vertices=np.unique(faces[hit]);candidates=[]
        for axis in range(3):
            for sign in (-1,1):
                move=np.maximum(size[axis]+2e-6-sign*local[vertices,axis],0.)
                candidates.append((float(move.max()),float(np.linalg.norm(move)),axis,sign,move))
        _,_,axis,sign,move=min(candidates,key=lambda x:x[:2])
        step=np.zeros((len(vertices),3));step[:,axis]=sign*move
        v[vertices]+=step@rotation.T@R/scale
        if np.linalg.norm(v-initial,axis=1).max()>.001:
            raise RuntimeError('Repair exceeds1mm bound; no candidate saved')
        changes.append(dict(geom=name,iteration=iteration,triangles=int(hit.sum()),vertices=len(vertices),axis=axis,sign=sign))
    else:raise RuntimeError('Local box repair stalled')
a.destination.mkdir(parents=True,exist_ok=False);data['offset']=v-data['reference_vertices'];np.savez(a.destination/'surface_corrective.npz',**data)
report=dict(candidate_only=True,frame=int(data['source_frame']),changes=changes,maximum_change_m=float(np.linalg.norm(v-initial,axis=1).max()),
    vertices_changed=int(np.count_nonzero(np.linalg.norm(v-initial,axis=1))),pose_parameters_unchanged=True,
    requires_independent_scene_contact_self_and_temporal_audit=True)
(a.destination/'box_repair_receipt.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
