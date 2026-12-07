"""Whole-body reach initializer for a held crate; collision repair is mandatory."""
import argparse,json,shutil
from pathlib import Path
import numpy as np,mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--seed-frame',type=int,required=True);p.add_argument('--frame',type=int,required=True);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json','object_scene_audit.json','approach_wrist_targets.npz']:
 if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True);shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
m=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));d=mujoco.MjData(m);motion=dict(np.load(src/'g1_motion.npz'));objects=np.load(src/'object_motion.npz');settings=json.loads((src/'manual_path_edits.json').read_text());grasp=json.loads(Path(settings['bimanual_grasp_candidate']).read_text());meta=json.loads((src/'retarget_receipt.json').read_text());human=np.load(src/'human_parameters.npz')
observed=human['incam_joints_smpl24']@np.array(meta['camera_to_robotworld_rotation']).T*meta['human_to_robot_scale']+meta['camera_position']
body=lambda name:mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,name)
feet=[body(s+'_ankle_roll_link') for s in ['left','right']];hands=[body(s+'_wrist_yaw_link') for s in ['left','right']]
elbows=[body(s+'_elbow_link') for s in ['left','right']];pelvis=body('pelvis');torso=body('torso_link')
if min(elbows+[pelvis,torso])<0:raise ValueError('Missing observed-posture body')
source_up=observed[a.frame,12]-observed[a.frame,0];source_up/=np.linalg.norm(source_up)
d.qpos[:]=motion['qpos'][a.seed_frame];mujoco.mj_kinematics(m,d)
foot_targets=d.xpos[feet].copy();foot_targets[:,:2]+=observed[a.frame,[7,8],:2]-observed[a.seed_frame,[7,8],:2];foot_rotations=d.xmat[feet].reshape(2,3,3).copy()
R=Rotation.from_quat(objects['quaternion_wxyz'][a.frame,[1,2,3,0]]).as_matrix();wrist_targets=[objects['position'][a.frame]+R@np.array(grasp[s]['wrist_position_in_object']) for s in ['left','right']];wrist_rotations=[R@np.array(grasp[s]['wrist_rotation_in_object']) for s in ['left','right']]
for s,start in [('left',23),('right',37)]:
 for j,value in zip(range(start,start+7),grasp[s]['finger_qpos']):d.qpos[m.jnt_qposadr[j]]=value
joints=[j for j in range(1,m.njnt) if '_hand_' not in (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) or '')];adr=m.jnt_qposadr[joints]
seed=np.r_[d.qpos[:3],Rotation.from_quat(d.qpos[[4,5,6,3]]).as_rotvec(),d.qpos[adr]];lower=np.r_[seed[:2]-1,.15,[-np.pi]*3,m.jnt_range[joints,0]];upper=np.r_[seed[:2]+1,1.1,[np.pi]*3,m.jnt_range[joints,1]]
def assign(x):
 d.qpos[:3]=x[:3];d.qpos[3:7]=Rotation.from_rotvec(x[3:6]).as_quat()[[3,0,1,2]];d.qpos[adr]=x[6:];mujoco.mj_kinematics(m,d)
def residual(x):
 assign(x);rows=[]
 for b,target,rot in zip(feet+hands,list(foot_targets)+wrist_targets,list(foot_rotations)+wrist_rotations):
  rows.extend(50*(d.xpos[b]-target));rows.extend(5*Rotation.from_matrix(rot@d.xmat[b].reshape(3,3).T).as_rotvec())
 # Choose the source-like elbow branch among redundant wrist solutions.
 # Wrists/feet dominate this initializer; collision fitting remains required.
 for b,j in zip(elbows,[18,19]):rows.extend(.5*(d.xpos[b]-d.xpos[pelvis]-(observed[a.frame,j]-observed[a.frame,0])))
 rows.extend(.5*np.cross(d.xmat[torso].reshape(3,3)[:,2],source_up))
 return np.r_[rows,.01*(x-seed)]
fit=least_squares(residual,np.clip(seed,lower+1e-8,upper-1e-8),bounds=(lower,upper),max_nfev=1000,ftol=1e-11,xtol=1e-11,gtol=1e-11);assign(fit.x)
errors=[float(np.linalg.norm(d.xpos[b]-t)) for b,t in zip(feet+hands,list(foot_targets)+wrist_targets)]
motion['qpos'][a.frame]=d.qpos;positions=[]
for q in motion['qpos']:d.qpos[:]=q;mujoco.mj_kinematics(m,d);positions.append(d.xpos.copy())
motion.update(root_translation=motion['qpos'][:,:3],root_quaternion_wxyz=motion['qpos'][:,3:7],joint_positions=motion['qpos'][:,7:],body_positions=np.array(positions));np.savez(dst/'g1_motion.npz',**motion)
receipt=dict(source=str(src),seed_frame=a.seed_frame,frame=a.frame,cost=float(fit.cost),evaluations=fit.nfev,feet_then_wrists_position_error_m=errors,collision_checked=False,candidate_only=True)
(dst/'fullbody_seed_receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
