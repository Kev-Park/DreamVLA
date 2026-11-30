"""Source-relative and inside-room review cameras; no behavioral scoring."""
import argparse,json,os,xml.etree.ElementTree as ET
from pathlib import Path
os.environ.setdefault('MUJOCO_GL','egl')
import cv2,mujoco,numpy as np
from scipy.spatial.transform import Rotation
from reconstruct_demo_environment import read_frame

def main():
 p=argparse.ArgumentParser();p.add_argument('--clip',type=int,required=True);p.add_argument('--output-root',type=Path);a=p.parse_args()
 root=Path.home()/'kevin';folder=(a.output_root or root/'eval_videos/demo_reconstruction_v6')/f'clip{a.clip:02d}'
 m=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'));d=mujoco.MjData(m)
 q=np.load(folder/'g1_motion.npz');o=np.load(folder/'object_motion.npz');frame=len(q['qpos'])//2
 d.qpos[:]=q['qpos'][frame];d.mocap_pos[0]=o['position'][frame];d.mocap_quat[0]=o['quaternion_wxyz'][frame];mujoco.mj_forward(m,d)
 meta=json.loads((folder/'retarget_receipt.json').read_text());C=np.array(meta['camera_position']);R=np.array(meta['camera_to_robotworld_rotation'])
 table=json.loads((folder/'scene_parameters.json').read_text())['table'];target=(q['qpos'][frame,:3]+np.array([*table['center_xy'],table['height']]))/2
 params=json.loads((folder/'environment/parameters.json').read_text());shared=json.loads((folder.parent/'shared_scene.json').read_text());tr=params['shared_scene'];rot=np.array(tr['rotation']);s=tr['scale'];t=np.array(tr['translation']);basis=np.array(shared['room_basis']);origin=np.array(shared['room_origin']);bd=shared['room_bounds']
 def room(p):return (origin+basis@np.array(p))@rot.T*s+t
 cameras=[('source',C,C+R[:,2]*3),('left',C-R[:,0]*.8,target),('right',C+R[:,0]*.8,target),('raised',C+[0,0,.65],target),('reverse',room([0,-.5,1.9]),target),('room_overview',room([bd[0]+.4,bd[3]-.4,bd[5]-.35]),room([0,bd[3]*.35,.6]))]
 tree=ET.parse(folder/'scene.xml');world=tree.getroot().find('worldbody')
 for name,pos,look in cameras:
  forward=look-pos;forward/=np.linalg.norm(forward);right=np.cross(forward,[0,0,1.]);right/=np.linalg.norm(right);up=np.cross(right,forward)
  orientation=R@np.diag([1,-1,-1]) if name=='source' else np.stack([right,up,-forward],axis=1)
  quat=Rotation.from_matrix(orientation).as_quat()[[3,0,1,2]]
  ET.SubElement(world,'camera',name='review_'+name,pos=' '.join(map(str,pos)),quat=' '.join(map(str,quat)),fovy=str(np.degrees(2*np.arctan(960/(2*meta['camera_intrinsics'][1][1])))) if name=='source' else '55')
 m=mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding='unicode'));d=mujoco.MjData(m);d.qpos[:]=q['qpos'][frame];d.mocap_pos[0]=o['position'][frame];d.mocap_quat[0]=o['quaternion_wxyz'][frame];mujoco.mj_forward(m,d)
 m.vis.global_.offwidth=800;m.vis.global_.offheight=600;renderer=mujoco.Renderer(m,width=800,height=600);images=[];checks=[]
 for name,pos,look in cameras:
  renderer.update_scene(d,camera='review_'+name);im=cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR)
  camera_id=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,'review_'+name)
  assert np.allclose(d.cam_xpos[camera_id],pos,atol=1e-6)
  forward=(look-pos)/np.linalg.norm(look-pos)
  assert np.allclose(-d.cam_xmat[camera_id].reshape(3,3)[:,2],forward,atol=1e-6)
  contrast=float(im.mean(axis=2).std());assert contrast>1.,f'{name}: nearly uniform render'
  checks.append(dict(camera=name,position_and_direction_match=True,spatial_intensity_std=contrast))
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
 (folder/'room_views_receipt.json').write_text(json.dumps(dict(frame=frame,cameras=[dict(name=n,position=p.tolist(),target=t.tolist()) for n,p,t in cameras],dimensions_each=[800,600],checks=checks,review_required=True),indent=2))
 print('ROOM_VIEWS',a.clip,flush=True)
if __name__=='__main__':main()
