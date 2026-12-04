"""Visually authored clip03 path correction, preserving the observed floor pickup."""
from pathlib import Path
import shutil,json
import numpy as np,mujoco
from scipy.interpolate import PchipInterpolator
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from fit_demo_dreamcontrol_hands import kin,write,belongs
BASE=Path.home()/'kevin/eval_videos'
p=BASE/'demo_reconstruction_v12_dreamcontrol_continuous/clip03';out=BASE/'demo_reconstruction_v12_manual12';dst=out/'clip03';dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json']:shutil.copy2(p/name,dst/name)
(dst/'environment').symlink_to((p/'environment').resolve(),target_is_directory=True);shutil.copy2(BASE/'demo_reconstruction_v12_review2/shared_scene.json',out/'shared_scene.json')
m=mujoco.MjModel.from_xml_path(str(dst/'scene.xml'));m.opt.disableflags=0;m.geom_margin[:]=.01;m.pair_margin[:]=.01;d=mujoco.MjData(m);motion=dict(np.load(dst/'g1_motion.npz'));old=np.load(BASE/'demo_reconstruction_v12_review2/clip03/g1_motion.npz');obj=dict(np.load(dst/'object_motion.npz'));n=len(motion['qpos']);q=np.tile(m.qpos0,(n,1));q[:,:7]=old['qpos'][:,:7]
for k,name in enumerate(old['joint_names']):q[:,m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,str(name))]]=old['qpos'][:,7+k]
# Embodiment clearance: place the shorter, wider robot beside
# the near table edge without moving the scene or demonstrated object.
q[:,:3]+=np.array([0.,0.,0.])
# Visually selected waypoints: bottle rests on the floor through the reach,
# then rises to waist height. Occluded depth estimates are deliberately replaced.
frames=[0,170,180,192,210,240,296];points=[[-.3036,.25175,.11155],[-.3036,.25175,.11155],[-.3036,.25175,.11155],[-.23,.36,.23],[-.17,.34,.40],[-.108,.296,.56],[-.108,.296,.56]]
object_path=PchipInterpolator(frames,points,axis=0)(np.arange(n));obj['position']=object_path;obj['quaternion_wxyz'][:]=[1,0,0,0]
feet=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,s+'_ankle_roll_link') for s in ['left','right']];wrists=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,s+'_wrist_yaw_link') for s in ['left','right']];torso=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'torso_link');pelvis=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'pelvis')
robot=[belongs(m,int(b),pelvis) for b in m.geom_bodyid];oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object')
jac=np.zeros((3,m.nv));jr=jac.copy();jother=jac.copy();diff=np.zeros(m.nv);poses=[];targets=[]
for f,prior in enumerate(q):
 d.qpos[:]=prior
 for j,value in zip(range(16,23),[.03,.35,0,.30,0,0,0]):d.qpos[m.jnt_qposadr[j]]=value
 for j,value in zip(range(30,37),[.10,-.35,0,.30,0,0,0]):d.qpos[m.jnt_qposadr[j]]=value
 kin(m,d);fp=d.xpos[feet].copy();fr=d.xmat[feet].reshape(2,3,3).copy();tr=d.xmat[torso].reshape(3,3).copy();left=d.xpos[wrists[0]].copy()+np.array([.08,-.06,0.])
 # A continuous interpolation of observed reach timing, not a phase-labelled loss.
 reach=PchipInterpolator([0,45,100,140,180,296],[0,0,.5,1,1,1])(f)
 direction=np.array([-.8115167,.58432922,0.]);R=np.column_stack((direction,np.cross([0,0,1],direction),[0,0,1]))
 grip=object_path[f]+np.array([0.,0.,.075]);local_grip=np.array([.15,.09,0.]);start_grip=d.xpos[wrists[1]]+d.xmat[wrists[1]].reshape(3,3)@local_grip;right=(1-reach)*start_grip+reach*grip;# Manually route the descending wrist outside the near table edge.
 outward=np.array([.58432922,.8115167,0.]);bump=4*reach*(1-reach)*np.exp(-((right[2]-.60)/.17)**2)
 right+=outward*.18*bump
 elbow=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'right_elbow_link');elbow_target=d.xpos[elbow].copy()+outward*(.10*bump+.08*reach)
 targets.append([left,right])
 if f:
  d.qpos[7:]=poses[-1][7:];d.qpos[2]=np.clip(poses[-1][2]+prior[2]-q[f-1,2],prior[2]-.35,prior[2]+.03)
 for j,value in zip(range(16,23),[.03,.35,0,.30,0,0,0]):d.qpos[m.jnt_qposadr[j]]=value
 for j in range(37,44):
  name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j);closed=0 if 'thumb_0' in name else -np.pi/3 if 'thumb_1' in name else -np.pi/2 if 'thumb_2' in name else np.pi/2;d.qpos[m.jnt_qposadr[j]]=closed*(.6 if 'thumb' in name else .7)*reach
 d.mocap_pos[0]=object_path[f];d.mocap_quat[0]=[1,0,0,0]
 for it in range(120):
  kin(m,d);rows=[];errors=[]
  for b,t,w in [(feet[0],fp[0],100),(feet[1],fp[1],100),(wrists[1],right,40),(elbow,elbow_target,3)]:
   point=d.xpos[b]+d.xmat[b].reshape(3,3)@local_grip if b==wrists[1] else d.xpos[b]
   mujoco.mj_jac(m,d,jac,None,point,b);rows.extend(jac*w);errors.extend((t-point)*w)
  for b,t,w in [(feet[0],fr[0],15),(feet[1],fr[1],15),(torso,tr,.3),(wrists[1],R,reach*2.)]:
   mujoco.mj_jac(m,d,None,jr,d.xpos[b],b);rows.extend(jr*w);errors.extend(Rotation.from_matrix(t@d.xmat[b].reshape(3,3).T).as_rotvec()*w)
  for contact in d.contact:
   b1=int(m.geom_bodyid[contact.geom1]);b2=int(m.geom_bodyid[contact.geom2])
   if not(robot[contact.geom1] or robot[contact.geom2]):continue
   clearance=.0002 if b1==oid or b2==oid else .005
   if contact.dist>=clearance:continue
   mujoco.mj_jac(m,d,jac,None,contact.pos,b1);mujoco.mj_jac(m,d,jother,None,contact.pos,b2);normal=np.array(contact.frame[:3]);row=normal@(jother-jac)
   if np.linalg.norm(row)>1e-9:rows.append(row*500);errors.append((clearance-contact.dist)*500)
  J=np.array(rows);e=np.array(errors);mujoco.mj_differentiatePos(m,diff,1,d.qpos,prior);active=np.array([k for k in range(m.nv) if k not in [0,1,3,4,5] and not 21<=k<35 and k<42]);A=J[:,active];delta=np.zeros(m.nv)
  lower=np.full(len(active),-.035);upper=np.full(len(active),.035)
  for k,v in enumerate(active):
   if v==2:lower[k]=max(lower[k],prior[2]-.35-d.qpos[2]);upper[k]=min(upper[k],prior[2]+.03-d.qpos[2])
   elif v>=6:
    j=v-5;adr=m.jnt_qposadr[j];lower[k]=max(lower[k],m.jnt_range[j,0]-d.qpos[adr]);upper[k]=min(upper[k],m.jnt_range[j,1]-d.qpos[adr])
  delta[active]=lsq_linear(np.vstack([A,np.eye(len(active))*.2]),np.r_[e,.2*diff[active]],bounds=(lower,upper),method='bvls',tol=1e-8,max_iter=80).x
  mujoco.mj_integratePos(m,d.qpos,delta,1)
  for j in range(1,m.njnt):
   a=m.jnt_qposadr[j];d.qpos[a]=np.clip(d.qpos[a],*m.jnt_range[j])
 for j in range(1,m.njnt):
  name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j)
  if name.startswith('right_hand_'):
   closed=0 if 'thumb_0' in name else -np.pi/3 if 'thumb_1' in name else -np.pi/2 if 'thumb_2' in name else np.pi/2
   d.qpos[m.jnt_qposadr[j]]=closed*(.6 if 'thumb' in name else .7)*reach
 poses.append(d.qpos.copy())
q=np.array(poses);q[:,7:]=gaussian_filter1d(q[:,7:],2,axis=0);q[:,:3]=gaussian_filter1d(q[:,:3],2,axis=0)
positions=[]
for f,pose in enumerate(q):d.qpos[:]=pose;kin(m,d);positions.append(d.xpos.copy())
motion.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:],body_positions=np.array(positions));np.savez(dst/'g1_motion.npz',**motion);np.savez(dst/'object_motion.npz',**obj)
write(dst/'manual_path_edits.json',dict(source_visual_review='Source comparison frames 0-296; floor contact through approximately frame180, then lift to waist',object_waypoint_frames=frames,object_waypoints=points,robot_start_offset_m=[0,0,0],left_hand_backward_offset_m=[.08,-.06,0],right_wrist_table_edge_detour_m=.18,grasp_height_above_object_center_m=.075,max_additional_crouch_m=.35,unused_left_arm_rest_pose=True,manual_unused_arm_joint_angles_rad=[.03,.35,0,.30,0,0,0],manual_reaching_elbow_outward_offset_m=.08,grasp_orientation='Bottle axis aligned with wrist Z; canonical geometric enclosure from demo_dreamcontrol_grasp/bottle_enclosure_axisz.json',review_status='Candidate requiring collision repair and visual re-review',physical_grasp_validated=False))
print('MANUAL_SEED_COMPLETE',flush=True)
