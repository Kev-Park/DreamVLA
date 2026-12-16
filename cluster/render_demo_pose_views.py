"""Inspect one articulated candidate pose from the source and three free cameras."""
import argparse
import json
import os
from pathlib import Path
import xml.etree.ElementTree as E
os.environ.setdefault('MUJOCO_GL', 'egl')
import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--frame',type=int,required=True);p.add_argument('--motion-file',type=Path);p.add_argument('--destination',type=Path);a=p.parse_args()
destination=a.destination or a.folder
destination.mkdir(parents=True,exist_ok=True)
meta=json.loads((a.folder/'retarget_receipt.json').read_text())
tree=E.parse(a.folder/'scene.xml');root=tree.getroot()
r=np.array(meta['camera_to_robotworld_rotation'])@np.diag([1,-1,-1])
quat=Rotation.from_matrix(r).as_quat()[[3,0,1,2]]
E.SubElement(root.find('worldbody'),'camera',name='review_source',pos=' '.join(map(str,meta['camera_position'])),quat=' '.join(map(str,quat)),fovy=str(np.degrees(2*np.arctan(960/(2*np.array(meta['camera_intrinsics'])[1,1])))))
m=mujoco.MjModel.from_xml_string(E.tostring(root,encoding='unicode'));m.vis.global_.offwidth=640;m.vis.global_.offheight=640
motion=np.load(a.motion_file or a.folder/'g1_motion.npz')
if 'fitted_frames' in motion:
 if a.frame not in motion['fitted_frames']:raise ValueError('Requested frame has not been fitted yet')
elif 'completed_frame' in motion and a.frame>int(motion['completed_frame']):raise ValueError('Requested frame has not been fitted yet')
q=motion['qpos']
if q.ndim==1:
 if 'source_frame' not in motion or int(motion['source_frame'])!=a.frame:raise ValueError('Single pose must identify the requested source frame')
elif 'frames' in motion and motion['frames'].ndim==1 and len(motion['frames'])==len(q):
 indices=np.flatnonzero(motion['frames']==a.frame)
 if len(indices)!=1:raise ValueError('Diagnostic snapshot must identify one pose for the requested frame')
 q=q[int(indices[0])]
else:q=q[a.frame]
if q.shape!=(m.nq,) or not np.isfinite(q).all():raise ValueError('Invalid pose dimensions or values')
d=mujoco.MjData(m);d.qpos[:]=q;o=np.load(a.folder/'object_motion.npz');d.mocap_pos[0]=o['position'][a.frame];d.mocap_quat[0]=o['quaternion_wxyz'][a.frame];mujoco.mj_forward(m,d)
renderer=mujoco.Renderer(m,height=640,width=640);panels=[]
for azimuth in [None,45,135,245]:
 if azimuth is None:camera='review_source';label='Source camera'
 else:
  camera=mujoco.MjvCamera();camera.lookat[:]=d.qpos[:3];camera.lookat[2]=.55;camera.distance=2.1;camera.azimuth=azimuth;camera.elevation=-15;label=f'Orbit {azimuth}'
 renderer.update_scene(d,camera=camera);img=renderer.render().copy();cv2.putText(img,f'{label}, frame {a.frame}',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1);panels.append(img)
image=np.concatenate([np.concatenate(panels[:2],axis=1),np.concatenate(panels[2:],axis=1)],axis=0)
cv2.imwrite(str(destination/f'pose_{a.frame:04d}_views.jpg'),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
panels=[]
for azimuth in [45,135,225,315]:
 camera=mujoco.MjvCamera();camera.lookat[:]=d.mocap_pos[0];camera.distance=.75;camera.azimuth=azimuth;camera.elevation=-20
 renderer.update_scene(d,camera=camera);img=renderer.render().copy();cv2.putText(img,f'Grasp orbit {azimuth}, frame {a.frame}',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1);panels.append(img)
image=np.concatenate([np.concatenate(panels[:2],axis=1),np.concatenate(panels[2:],axis=1)],axis=0)
cv2.imwrite(str(destination/f'grasp_{a.frame:04d}_views.jpg'),cv2.cvtColor(image,cv2.COLOR_RGB2BGR));renderer.close();print('POSE_VIEWS_COMPLETE',flush=True)
