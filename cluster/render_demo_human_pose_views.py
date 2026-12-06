"""Inspect reconstructed parametric human skin against the scene from four views."""
import argparse
import json
import os
import sys
import torch
from pathlib import Path
import xml.etree.ElementTree as E
os.environ.setdefault('MUJOCO_GL', 'egl')
import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--frame',type=int,required=True)
corrections=p.add_mutually_exclusive_group();corrections.add_argument('--surface-correction',type=Path);corrections.add_argument('--surface-sequence',type=Path);a=p.parse_args()
meta=json.loads((a.folder/'retarget_receipt.json').read_text())
tree=E.parse(a.folder/'scene.xml');root=tree.getroot()
r=np.array(meta['camera_to_robotworld_rotation'])@np.diag([1,-1,-1])
quat=Rotation.from_matrix(r).as_quat()[[3,0,1,2]]
E.SubElement(root.find('worldbody'),'camera',name='review_source',pos=' '.join(map(str,meta['camera_position'])),quat=' '.join(map(str,quat)),fovy=str(np.degrees(2*np.arctan(960/(2*np.array(meta['camera_intrinsics'])[1,1])))))
torch.set_num_threads(1)
gvhmr=Path.home()/'kevin/GVHMR';os.chdir(gvhmr);sys.path.insert(0,str(gvhmr))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
h=np.load(a.folder/'human_parameters.npz');human=SmplxLite().eval()
from demo_human_surface import load_surface
human=load_surface(human,a.folder)
params={k:torch.tensor(h['incam_'+k][a.frame:a.frame+1]) for k in ['body_pose','betas','global_orient','transl']}
if 'incam_other_pose' in h.files:human.other_default_pose=torch.tensor(h['incam_other_pose'][a.frame:a.frame+1])
with torch.no_grad():vertices=human(**params).numpy()[0]
if a.surface_correction:
 correction=np.load(a.surface_correction)
 if not np.array_equal(correction['faces'],human.faces) or not np.allclose(vertices,correction['reference_vertices'],atol=1e-6,rtol=0):raise ValueError('Surface correction does not match this exact parametric pose')
 vertices=vertices+correction['offset']
if a.surface_sequence:
 sequence=np.load(a.surface_sequence)
 if not np.array_equal(sequence['faces'],human.faces):raise ValueError('Surface sequence topology mismatch')
 selected=np.flatnonzero(sequence['frames']==a.frame)
 if len(selected)!=1:raise ValueError('Requested frame absent or duplicated in surface sequence')
 offset=sequence['offsets'][selected[0]]
 if offset.shape!=vertices.shape or not np.isfinite(offset).all():raise ValueError('Invalid surface offsets')
 vertices=vertices+offset
vertices=vertices@np.array(meta['camera_to_robotworld_rotation']).T*meta['human_to_robot_scale']+meta['camera_position']
world=root.find('worldbody')
for child in list(world):
 if child.tag=='body' and child.get('name')=='pelvis':world.remove(child)
for tag in ['contact','actuator','sensor','keyframe','equality']:
 for child in root.findall(tag):root.remove(child)
E.SubElement(root.find('asset'),'mesh',name='human_skin_review',vertex=' '.join(map(str,vertices.ravel())),face=' '.join(map(str,human.faces.ravel())))
body=E.SubElement(world,'body',name='human_skin_review');E.SubElement(body,'geom',type='mesh',mesh='human_skin_review',rgba='.65 .58 .51 1',contype='0',conaffinity='0')
m=mujoco.MjModel.from_xml_string(E.tostring(root,encoding='unicode'));m.vis.global_.offwidth=640;m.vis.global_.offheight=640
d=mujoco.MjData(m);o=np.load(a.folder/'object_motion.npz');d.mocap_pos[0]=o['position'][a.frame];d.mocap_quat[0]=o['quaternion_wxyz'][a.frame];mujoco.mj_forward(m,d)
renderer=mujoco.Renderer(m,height=640,width=640);panels=[]
for azimuth in [None,45,135,245]:
 if azimuth is None:camera='review_source';label='Source camera'
 else:
  camera=mujoco.MjvCamera();camera.lookat[:]=vertices.mean(0);camera.lookat[2]=.55;camera.distance=2.1;camera.azimuth=azimuth;camera.elevation=-15;label=f'Orbit {azimuth}'
 renderer.update_scene(d,camera=camera);img=renderer.render().copy();cv2.putText(img,f'{label}, frame {a.frame}',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1);panels.append(img)
image=np.concatenate([np.concatenate(panels[:2],axis=1),np.concatenate(panels[2:],axis=1)],axis=0)
suffix='_corrected' if a.surface_correction or a.surface_sequence else ''
cv2.imwrite(str(a.folder/f'human_pose_{a.frame:04d}{suffix}_views.jpg'),cv2.cvtColor(image,cv2.COLOR_RGB2BGR));renderer.close();print('POSE_VIEWS_COMPLETE',flush=True)
