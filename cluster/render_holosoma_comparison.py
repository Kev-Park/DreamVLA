"""Raw Holosoma comparison on DreamControl G1, with native geometry diagnostics."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import json,subprocess,sys,hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2,mujoco,numpy as np
from scipy.spatial.transform import Rotation

root=Path.home()/'kevin';repo=Path(__file__).resolve().parents[1]
study=root/'eval_videos/motion_extraction_20261217';name=sys.argv[1]
method=sys.argv[2] if len(sys.argv)>2 else 'gem'
out=study/f'holosoma_{method}/review/{name}';out.mkdir(parents=True,exist_ok=True)
raw=study/f'holosoma_{method}/motions/{name}.npz';motion=np.load(raw);q=motion['qpos']
assert q.ndim==2 and q.shape[1]==36 and np.isfinite(q).all()
view=np.load(out/'view_inputs.npz');receipt=json.loads((study/f'holosoma_{method}/inputs/{name}.receipt.json').read_text())
assert len(q)==receipt['frames']==len(view['camera_joints'])
scale=receipt['holosoma_scale'];offset=receipt['holosoma_floor_offset_before_scaling']
axis=np.array(receipt['axis_rotation']);R=axis@view['camera_to_global_rotation']
C=(view['camera_global_position']@axis.T-np.array([0,0,offset]))*scale
Rs=R if R.ndim==3 else np.tile(R,(len(q),1,1));Cs=C if C.ndim==2 else np.tile(C,(len(q),1));Ks=view['K'] if view['K'].ndim==3 else np.tile(view['K'],(len(q),1,1))
R,C,K=Rs[0],Cs[0],Ks[0]
donor=repo/'Sim2Real/resources/robots/g1_description/g1_29dof_with_hand.xml'
xml=ET.parse(donor).getroot();xml.find('compiler').set('meshdir',str(donor.parent/'meshes'))
world=xml.find('worldbody')
for block in xml.findall('worldbody'):
 for geom in list(block.findall('geom')):
  if geom.get('type')=='plane':block.remove(geom)
ET.SubElement(world,'geom',name='review_ground',type='plane',size='10 10 .1',rgba='.78 .81 .84 1')
ET.SubElement(world,'light',pos='0 -2 5',dir='0 0 -1',diffuse='.8 .8 .8')
cap=cv2.VideoCapture(str(root/f'incoming/demo_vid/{name}.mov'))
W=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));H=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
quat=Rotation.from_matrix(R@np.diag([1,-1,-1])).as_quat()[[3,0,1,2]]
ET.SubElement(world,'camera',name='source',pos=' '.join(map(str,C)),quat=' '.join(map(str,quat)),fovy=str(np.degrees(2*np.arctan(H/(2*K[1,1])))))
model=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'));data=mujoco.MjData(model)
model.vis.global_.offwidth=610;model.vis.global_.offheight=480
old=mujoco.MjModel.from_xml_path(str(root/'holosoma/src/holosoma_retargeting/holosoma_retargeting/models/g1/g1_29dof.xml'))
mapped=np.tile(model.qpos0,(len(q),1));mapped[:,:7]=q[:,:7]
for j in range(1,old.njnt):
 dst=model.joint(old.joint(j).name).qposadr[0];mapped[:,dst]=q[:,old.jnt_qposadr[j]]
np.savez(out/'dreamcontrol_motion.npz',qpos=mapped,fps=30.,joint_names=np.array([model.joint(j).name for j in range(model.njnt)]))
renderer=mujoco.Renderer(model,height=480,width=610)
alt=mujoco.MjvCamera();alt.lookat[:]=np.mean(q[:,:3],axis=0);alt.lookat[2]=.72;alt.distance=2.7;alt.azimuth=130;alt.elevation=-12
def writer(path):return subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1830x480','-r','30','-i','-','-an','-c:v','libx264','-threads','1','-crf','20','-pix_fmt','yuv420p',str(path)],stdin=subprocess.PIPE)
robot=writer(out/'robot_comparison.mp4');human=writer(out/'human_comparison.mp4')
parents=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21]
worst=0.;bad_frames=0;pairs={};limit_error=0.;snapshots=[];human_snapshots=[]
try:
 for f in range(len(q)):
  ok,im=cap.read();assert ok
  original=cv2.cvtColor(cv2.resize(im,(610,480)),cv2.COLOR_BGR2RGB)
  R,C,K=Rs[f],Cs[f],Ks[f]
  cam_id=model.camera('source').id;model.cam_pos[cam_id]=C;model.cam_quat[cam_id]=Rotation.from_matrix(R@np.diag([1,-1,-1])).as_quat()[[3,0,1,2]]
  model.cam_fovy[cam_id]=np.degrees(2*np.arctan(H/(2*K[1,1])))
  data.qpos[:]=mapped[f];mujoco.mj_forward(model,data)
  renderer.update_scene(data,camera='source');front=renderer.render().copy()
  renderer.update_scene(data,camera=alt);side=renderer.render().copy()
  bad=False
  for contact in data.contact:
   depth=max(0.,-float(contact.dist));worst=max(worst,depth)
   if depth>.001:
    bad=True;key=' | '.join(model.geom(int(g)).name or f'geom{g}' for g in contact.geom)
    pairs[key]=max(pairs.get(key,0.),depth)
  bad_frames+=int(bad)
  for j in range(model.njnt):
   if model.jnt_limited[j]:
    value=data.qpos[model.jnt_qposadr[j]];lo,hi=model.jnt_range[j]
    limit_error=max(limit_error,float(lo-value),float(value-hi))
  panel=[original.copy(),front,side]
  for im2,label in zip(panel,['Source video','Holosoma G1: source viewpoint','Holosoma G1: alternate viewpoint']):cv2.putText(im2,f'{label} | f{f}',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.45,(230,100,30),1)
  joined=np.hstack(panel);robot.stdin.write(joined.tobytes())
  p=view['camera_joints'][f];uv=p@K.T;uv=uv[:,:2]/uv[:,2:];uv*=np.array([610/W,480/H])
  overlay=original.copy();other=np.full_like(original,240)
  centered=p-p[0];rot=Rotation.from_euler('y',60,degrees=True).as_matrix();v=(centered@rot.T)[:,:2]*200+[305,235]
  for canvas,points in [(overlay,uv),(other,v)]:
   for j,parent in enumerate(parents[:len(points)]):
    if parent>=0:cv2.line(canvas,tuple(points[parent].astype(int)),tuple(points[j].astype(int)),(245,140,20),2)
   for xy in points:cv2.circle(canvas,tuple(xy.astype(int)),3,(180,40,40),-1)
  hp=[original.copy(),overlay,other]
  for im2,label in zip(hp,['Source video',f'{method.upper()} 3D: source projection',f'{method.upper()} 3D: alternate view']):cv2.putText(im2,f'{label} | f{f}',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.45,(230,100,30),1)
  human.stdin.write(np.hstack(hp).tobytes())
  if f in [0,len(q)//2,len(q)-1]:snapshots.append(joined);human_snapshots.append(np.hstack(hp))
finally:
 cap.release();renderer.close();robot.stdin.close();human.stdin.close()
 assert robot.wait()==0 and human.wait()==0
assert cv2.imwrite(str(out/'three_frame_comparison.jpg'),cv2.cvtColor(np.vstack(snapshots),cv2.COLOR_RGB2BGR))
assert cv2.imwrite(str(out/'human_three_frame_comparison.jpg'),cv2.cvtColor(np.vstack(human_snapshots),cv2.COLOR_RGB2BGR))
report={'frames':len(q),'fps':30,'source_motion_sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),
 'finite':True,'joint_limit_max_violation_rad':limit_error,'root_quaternion_norm_max_error':float(np.max(np.abs(np.linalg.norm(q[:,3:7],axis=1)-1))),
 'max_body_joint_step_deg':float(np.degrees(np.max(np.abs(np.diff(q[:,7:],axis=0))))),
 'max_root_step_m':float(np.max(np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1))),
 'native_contact_max_penetration_m':worst,'native_contact_frames_over_1mm':bad_frames,
 'native_contact_pairs_over_1mm':pairs,'collision_scope':'DreamControl native collision configuration plus flat ground; no room/object or swept collision audit',
 'geometry_bodies':{model.geom(g).name or f'geom{g}':model.body(int(model.geom_bodyid[g])).name for g in range(model.ngeom)},
 'finger_motion':'DreamControl hands at neutral; body retargeting only','method':method,'source_camera_registration':{'R_first':Rs[0].tolist(),'C_first':Cs[0].tolist(),'scale':scale,'floor_offset':offset},
 'environment':'neutral review floor; reconstructed room unchanged','dynamics_validated':False,'accepted':False}
(out/'audit.json').write_text(json.dumps(report,indent=2));print('HOLOSOMA_REVIEW_READY',name,flush=True)
