"""Lossless fixed-camera viewpoint checks of procedural scene completion."""
import argparse,json,os
from pathlib import Path
os.environ.setdefault('MUJOCO_GL','egl')
import cv2
import mujoco
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--clip',type=int,required=True);p.add_argument('--output-root',type=Path,default=Path.home()/'kevin/eval_videos/demo_reconstruction_v4');a=p.parse_args()
 f=a.output_root/f'clip{a.clip:02d}'
 m=mujoco.MjModel.from_xml_path(str(f/'scene.xml'));d=mujoco.MjData(m)
 motion=np.load(f/'g1_motion.npz');obj=np.load(f/'object_motion.npz');frame=len(motion['qpos'])//2
 d.qpos[:]=motion['qpos'][frame];d.mocap_pos[0]=obj['position'][frame];d.mocap_quat[0]=obj['quaternion_wxyz'][frame];mujoco.mj_forward(m,d)
 m.vis.global_.offwidth=800;m.vis.global_.offheight=600
 renderer=mujoco.Renderer(m,width=800,height=600);cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[0,0,.7];cam.distance=3.;cam.elevation=-15
 images=[]
 for azimuth in [60,90,120]:
  cam.azimuth=azimuth;renderer.update_scene(d,camera=cam);im=renderer.render().copy();images.append(im)
  cv2.imwrite(str(f/f'view_{azimuth}.png'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,0])
 renderer.close()
 cv2.imwrite(str(f/'novel_views.png'),cv2.cvtColor(np.concatenate(images,axis=1),cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,0])
 (f/'novel_views_receipt.json').write_text(json.dumps({'frame':frame,'azimuths_degrees':[60,90,120],'dimensions_each':[800,600],'review_required':True},indent=2))
if __name__=='__main__':main()
