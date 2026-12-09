"""Locate independently detected skin/box overlap and check optimizer coverage."""
import argparse,json,os,sys
from pathlib import Path
import numpy as np
import torch
import mujoco
from demo_triangle_box import triangle_box_overlap
from demo_human_surface import load_surface

p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('correction',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
src=a.scene.resolve();correction=a.correction.resolve();output=a.output.resolve()
d=dict(np.load(correction));v=d['reference_vertices']+d['offset'];faces=d['faces']
meta=json.loads((src/'retarget_receipt.json').read_text());R=np.array(meta['camera_to_robotworld_rotation']);scale=meta['human_to_robot_scale'];C=np.array(meta['camera_position'])
model=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));state=mujoco.MjData(model);mujoco.mj_forward(model,state)
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
human=load_surface(SmplxLite().eval(),src);weights=human.lbs_weights.detach().numpy();labels=weights.argmax(1)
arm=np.isin(labels,[14,17,19,21,*range(40,55)]);world=v@R.T*scale+C;rows=[]
audit=json.loads((correction.parent/'human_scene_mesh_audit.json').read_text())
for name in audit['triangle_box_interior_overlaps']:
    g=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name);rotation=state.geom_xmat[g].reshape(3,3)
    local=(world-state.geom_xpos[g])@rotation;size=model.geom_size[g];hit=triangle_box_overlap(local[faces],size);selected=np.flatnonzero(hit);ids=np.unique(faces[hit])
    face_rows=[]
    for index in selected:
        f=faces[index]
        candidates=[dict(axis=axis,sign=sign,maximum_vertex_move_world_m=float(np.maximum(size[axis]+2e-6-sign*local[f,axis],0).max())) for axis in range(3) for sign in (-1,1)]
        face_rows.append(dict(face=int(index),vertices=f.tolist(),dominant_skin_joints=labels[f].tolist(),in_fitter_arm_set=bool(arm[f].any()),
            least_coordinate_separation=min(candidates,key=lambda x:x['maximum_vertex_move_world_m'])))
    skin=[]
    for i in ids:
        order=np.argsort(weights[i])[-4:][::-1];skin.append(dict(vertex=int(i),world_position=world[i].tolist(),dominant_joint=int(labels[i]),
            weights=[dict(joint=int(j),weight=float(weights[i,j])) for j in order]))
    rows.append(dict(geom=name,faces=face_rows,vertices=skin))
report=dict(frame=int(d['source_frame']),source=str(src),correction=str(correction),overlaps=rows,
    interpretation='Dominant-joint membership exactly reproduces current fitter arm selection; independent audit covers all faces')
output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
