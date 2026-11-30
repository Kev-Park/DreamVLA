"""Source-relative and inside-room review cameras; no behavioral scoring."""
import argparse,json,os
from pathlib import Path
os.environ.setdefault('MUJOCO_GL','egl')
import cv2,mujoco,numpy as np
from scipy.spatial.transform import Rotation
from reconstruct_demo_environment import read_frame

def main():
 p=argparse.ArgumentParser();p.add_argument('--clip',type=int,required=True);a=p.parse_args()
 root=Path.home()/'kevin';folder=root/f'eval_videos/demo_reconstruction_v6/clip{a.clip:02d}'
 m=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'));d=mujoco.MjData(m)
 q=np.load(folder/'g1_motion.npz');o=np.load(folder/'object_motion.npz');frame=len(q['qpos'])//2
 d.qpos[:]=q['qpos'][frame];d.mocap_pos[0]=o['position'][frame];d.mocap_quat[0]=o['quaternion_wxyz'][frame];mujoco.mj_forward(m,d)
 meta=json.loads((folder/'retarget_receipt.json').read_text());C=np.array(meta['camera_position']);R=np.array(meta['camera_to_robotworld_rotation'])
 table=json.loads((folder/'scene_parameters.json').read_text())['table'];target=(q['qpos'][frame,:3]+np.array([*table['center_xy'],table['height']]))/2
 params=json.loads((folder/'environment/parameters.json').read_text());shared=json.loads((folder.parent/'shared_scene.json').read_text());tr=params['shared_scene'];rot=np.array(tr['rotation']);s=tr['scale'];t=np.array(tr['translation']);basis=np.array(shared['room_basis']);origin=np.array(shared['room_origin']);bd=shared['room_bounds']
 def room(p):return (origin+basis@np.array(p))@rot.T*s+t
 cameras=[('source',C,target),('left',C-R[:,0]*.8,target),('right',C+R[:,0]*.8,target),('raised',C+[0,0,.65],target),('reverse',room([0,-.5,1.9]),target),('room_overview',room([bd[0]+.4,bd[3]-.4,bd[5]-.35]),room([0,bd[3]*.35,.6]))]
 m.vis.global_.offwidth=800;m.vis.global_.offheight=600;renderer=mujoco.Renderer(m,width=800,height=600);images=[]
 for name,pos,look in cameras:
  cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=look
  v=pos-look;cam.distance=np.linalg.norm(v);cam.azimuth=np.degrees(np.arctan2(v[1],v[0]));cam.elevation=-np.degrees(np.arctan2(v[2],np.linalg.norm(v[:2])))
  renderer.update_scene(d,camera=cam);im=cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR)
  cv2.putText(im,name,(15,28),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),1)
  cv2.imwrite(str(folder/f'room_{name}.png'),im,[cv2.IMWRITE_PNG_COMPRESSION,0]);images.append(im)
 renderer.close();cv2.imwrite(str(folder/'room_views.png'),np.concatenate([np.concatenate(images[:3],axis=1),np.concatenate(images[3:],axis=1)],axis=0),[cv2.IMWRITE_PNG_COMPRESSION,0])
 # Inventory annotations are source evidence regions, not claimed pixel coverage.
 if a.clip==1:
  im=read_frame(root/'incoming/demo_vid/clip01.mov')
  for i,entry in enumerate(shared['inventory']):
   if not entry['source_region_clip01']:continue
   x1,y1,x2,y2=entry['source_region_clip01'];cv2.rectangle(im,(x1,y1),(min(x2,1219),min(y2,959)),(40,200,240),2)
   cv2.putText(im,f'{i}: '+entry['name'],(x1+4,min(y1+20,940)),cv2.FONT_HERSHEY_SIMPLEX,.45,(40,200,240),1)
  cv2.imwrite(str(folder/'source_inventory.png'),im,[cv2.IMWRITE_PNG_COMPRESSION,0])
 (folder/'room_views_receipt.json').write_text(json.dumps(dict(frame=frame,cameras=[dict(name=n,position=p.tolist(),target=t.tolist()) for n,p,t in cameras],dimensions_each=[800,600],review_required=True),indent=2))
 print('ROOM_VIEWS',a.clip,flush=True)
if __name__=='__main__':main()
