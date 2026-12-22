"""Depth-composite raw G1 and human overlays with JOSH's native colored points."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import hashlib,json,subprocess,sys,time,xml.etree.ElementTree as ET
from pathlib import Path
import cv2,mujoco,numpy as np
from scipy.spatial.transform import Rotation

root=Path.home()/'kevin';base=root/'eval_videos';study=base/'motion_extraction_20261217';repo=Path(__file__).resolve().parents[1]
clip=sys.argv[1];out=base/'josh_native_scene_review_20261221'/clip;src=study/f'holosoma_josh/review/{clip}'
cloud=np.load(out/'scene_points.npz');points=cloud['points'];colors=cloud['colors'];q=np.load(src/'dreamcontrol_motion.npz')['qpos']
view=np.load(src/'view_inputs.npz');meta=json.loads((study/f'holosoma_josh/inputs/{clip}.receipt.json').read_text())
axis=np.asarray(meta['axis_rotation']);scale=meta['holosoma_scale'];offset=meta['holosoma_floor_offset_before_scaling']
Rs=axis@view['camera_to_global_rotation'];Cs=(view['camera_global_position']@axis.T-[0,0,offset])*scale
human=(view['global_joints']@axis.T-[0,0,offset])*scale
donor=repo/'Sim2Real/resources/robots/g1_description/g1_29dof_with_hand.xml';xml=ET.parse(donor).getroot();xml.find('compiler').set('meshdir',str(donor.parent/'meshes'))
for block in xml.findall('worldbody'):
 for g in list(block.findall('geom')):
  if g.get('type')=='plane':block.remove(g)
world=xml.find('worldbody');ET.SubElement(world,'camera',name='review');ET.SubElement(world,'light',pos='0 -2 5',dir='0 0 -1')
model=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'));d=mujoco.MjData(model)
model.vis.global_.offwidth=610;model.vis.global_.offheight=480;renderer=mujoco.Renderer(model,height=480,width=610)
target=np.mean(q[:,:3],axis=0);altC=Cs[0]+.7*Rs[0,:,0]+[0,0,.25]
forward=target-altC;forward/=np.linalg.norm(forward);right=np.cross(forward,[0,0,1.]);right/=np.linalg.norm(right);down=np.cross(forward,right);altR=np.column_stack([right,down,forward])
altK=np.array([[500.,0,305],[0,500.,240],[0,0,1.]])
parents=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]
def background(R,C,K):
 cam=(points-C)@R;valid=cam[:,2]>.02;cam=cam[valid];col=colors[valid];uv=cam@K.T;uv=np.rint(uv[:,:2]/uv[:,2:]).astype(np.int32)
 keep=(uv[:,0]>=0)&(uv[:,0]<610)&(uv[:,1]>=0)&(uv[:,1]<480);uv=uv[keep];z=cam[keep,2];col=col[keep]
 idx=uv[:,1]*610+uv[:,0];order=np.argsort(z,kind='stable');idx=idx[order];unique,first=np.unique(idx,return_index=True);select=order[first]
 image=np.full((480*610,3),28,np.uint8);depth=np.full(480*610,np.inf);image[unique]=col[select];depth[unique]=z[select]
 return image.reshape(480,610,3),depth.reshape(480,610)
def robot_view(R,C,K,f,bg,zscene):
 cid=model.camera('review').id;model.cam_pos[cid]=C;model.cam_quat[cid]=Rotation.from_matrix(R@np.diag([1,-1,-1])).as_quat()[[3,0,1,2]];model.cam_fovy[cid]=np.degrees(2*np.arctan(480/(2*K[1,1])))
 d.qpos[:]=q[f];mujoco.mj_forward(model,d);renderer.update_scene(d,camera='review');image=renderer.render().copy();renderer.enable_depth_rendering();depth=renderer.render().copy();renderer.disable_depth_rendering()
 renderer.enable_segmentation_rendering();seg=renderer.render().copy();renderer.disable_segmentation_rendering()
 result=bg.copy();visible=(depth<zscene)&(seg[:,:,0]>=0);result[visible]=image[visible];return result
def human_view(R,C,K,f,bg):
 cam=(human[f]-C)@R;uv=cam@K.T;uv=uv[:,:2]/uv[:,2:];result=bg.copy()
 for j,parent in enumerate(parents):
  if parent>=0 and min(cam[j,2],cam[parent,2])>.02:cv2.line(result,tuple(uv[parent].astype(int)),tuple(uv[j].astype(int)),(255,150,25),2)
 return result
def writer(name):return subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1830x480','-r','30','-i','-','-an','-c:v','libx264','-threads','1','-crf','20','-pix_fmt','yuv420p',str(out/name)],stdin=subprocess.PIPE)
robot=writer('robot_native_scene.mp4');hw=writer('human_native_scene.mp4');capture=cv2.VideoCapture(str(root/f'incoming/demo_vid/{clip}.mov'));sheets=[];hsheets=[];start=time.time()
altbg,altdepth=background(altR,altC,altK)
receipt={'complete':False,'pid':os.getpid(),'started':start,'clip':clip,'frames':len(q)}
def save():(out/'render_receipt.json').write_text(json.dumps(receipt,indent=2))
save()
try:
 for f in range(len(q)):
  ok,im=capture.read();assert ok;original=cv2.cvtColor(cv2.resize(im,(610,480)),cv2.COLOR_BGR2RGB);K=view['K'][f].copy();K[0,:]*=.5;K[1,:]*=.5
  assert abs(K[0,0]-K[1,1])<2 and abs(K[0,2]-305)<2 and abs(K[1,2]-240)<2,'Unexpected noncentered camera'
  bg,depth=background(Rs[f],Cs[f],K);rp=[original.copy(),robot_view(Rs[f],Cs[f],K,f,bg,depth),robot_view(altR,altC,altK,f,altbg,altdepth)]
  hp=[original.copy(),human_view(Rs[f],Cs[f],K,f,bg),human_view(altR,altC,altK,f,altbg)]
  for panels,labels in [(rp,['Original','G1 + native JOSH scene','Alternate: G1 + native scene']),(hp,['Original','Human skeleton + native scene','Alternate: human + native scene'])]:
   for panel,label in zip(panels,labels):cv2.rectangle(panel,(0,0),(610,30),(0,0,0),-1);cv2.putText(panel,f'{label} | {f}',(8,21),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1)
  joined=np.hstack(rp);hj=np.hstack(hp);robot.stdin.write(joined.tobytes());hw.stdin.write(hj.tobytes())
  if f in [0,len(q)//2,len(q)-1]:sheets.append(joined);hsheets.append(hj)
  if f%30==0:receipt['last_frame']=f;save();print('NATIVE_FRAME',clip,f,flush=True)
 cv2.imwrite(str(out/'robot_three_frame.jpg'),cv2.cvtColor(np.vstack(sheets),cv2.COLOR_RGB2BGR));cv2.imwrite(str(out/'human_three_frame.jpg'),cv2.cvtColor(np.vstack(hsheets),cv2.COLOR_RGB2BGR))
 receipt.update(complete=True,fps=30,dimensions=[1830,480],source_motion_sha256=hashlib.sha256((src/'dreamcontrol_motion.npz').read_bytes()).hexdigest(),source_motion_modified=False,room_registration_applied=False,scene='JOSH optimized point cloud initialized from Pi3X',human_overlay='Skeleton lines, without surface occlusion; not SMPL mesh rendering',point_render='One-pixel z-buffered samples; no hole filling or fabricated surfaces',collision_report=str(src/'audit.json'),limitations=['Missing scene geometry remains visible as holes.','Scene points are not a watertight collision model.','Robot camera assumes centered isotropic intrinsics within the checked tolerance.','The extracted scene can contain duplicated surfaces or moving-object remnants.'],accepted=False)
except Exception as e:
 receipt.update(complete=False,error=repr(e));raise
finally:
 capture.release();renderer.close();robot.stdin.close();hw.stdin.close();codes=[robot.wait(),hw.wait()]
 if any(codes):receipt.update(complete=False,encoder_exit_codes=codes)
 receipt['finished']=time.time();save()
 assert not any(codes),codes
