"""Render three views of the checked articulated bottle enclosure."""
import os,json,argparse
from pathlib import Path
os.environ.setdefault('MUJOCO_GL','egl')
import mujoco,numpy as np,cv2
parser=argparse.ArgumentParser();parser.add_argument('--folder',type=Path,default=Path.home()/'kevin/eval_videos/demo_dreamcontrol_grasp');args=parser.parse_args()
p=args.folder;a=json.loads((p/'bottle_enclosure_axisz.json').read_text())['best'];m=mujoco.MjModel.from_xml_path(str(p/'canonical_hand_scene.xml'));m.vis.global_.offwidth=512;m.vis.global_.offheight=512;d=mujoco.MjData(m)
inverse=np.array(a['object_quaternion_in_wrist'])*[1,-1,-1,-1];matrix=np.zeros(9);mujoco.mju_quat2Mat(matrix,inverse)
d.qpos[:7]=np.r_[[0,0,0],inverse];d.qpos[7:]=a['finger_qpos'];d.mocap_pos[0]=matrix.reshape(3,3)@a['object_center_in_wrist'];d.mocap_quat[0]=[1,0,0,0];mujoco.mj_forward(m,d);r=mujoco.Renderer(m,height=512,width=512);views=[]
for azimuth,elevation in [(45,-15),(135,-20),(230,-10)]:
 c=mujoco.MjvCamera();c.lookat[:]=d.mocap_pos[0];c.distance=.45;c.azimuth=azimuth;c.elevation=elevation;r.update_scene(d,camera=c);im=r.render().copy();cv2.putText(im,f'azimuth {azimuth}',(12,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1);views.append(im)
r.close();cv2.imwrite(str(p/'bottle_enclosure_views.png'),cv2.cvtColor(np.concatenate(views,axis=1),cv2.COLOR_RGB2BGR));print('GRASP_RENDER_COMPLETE',flush=True)
