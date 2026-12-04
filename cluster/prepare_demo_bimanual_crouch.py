"""Bilateral whole-body IK initialization; collision repair/audit remains mandatory."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import kin,write

def run(clip,full=False):
 b=Path.home()/'kevin/eval_videos';src=b/f'demo_reconstruction_v12_crate_front_seeds/clip{clip:02d}';dst=b/f'demo_reconstruction_v12_crate_bilateral_{"path2" if full else "seeds"}/clip{clip:02d}';dst.mkdir(parents=True,exist_ok=False)
 for p in src.iterdir():
  if p.is_file():shutil.copy2(p,dst/p.name)
 (dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True);shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
 m=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));d=mujoco.MjData(m)
 motion=dict(np.load(src/'g1_motion.npz'));q=motion['qpos'];objects=np.load(src/'object_motion.npz');settings=json.loads((src/'manual_path_edits.json').read_text());support=np.load(Path(settings['support_reference'])/'g1_motion.npz')['qpos']
 dims=np.array(json.loads((src/'scene_parameters.json').read_text())['object']['dimensions']);grasp=json.loads((b/'demo_dreamcontrol_grasp_geometry2/rail_enclosure_axisz.json').read_text())['best'];offset=np.array(grasp['object_center_in_wrist'])
 feet=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,s+'_ankle_roll_link') for s in ['left','right']];hands=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,s+'_wrist_yaw_link') for s in ['right','left']]
 joints=[j for j in range(1,m.njnt) if 'hand_' not in mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j)];active=np.r_[np.arange(6),m.jnt_dofadr[joints]];dim=len(active);jp=np.zeros((3,m.nv));jr=jp.copy();rows=[]
 for f in (range(len(q)) if full else [settings['contact_frame'],len(q)-1]):
  d.qpos[:]=support[f];kin(m,d);fp=d.xpos[feet].copy();fp[1,:2]+=[.06,.08];fr=d.xmat[feet].reshape(2,3,3).copy();d.qpos[:]=q[f]
  R=Rotation.from_quat(objects['quaternion_wxyz'][f,[1,2,3,0]]).as_matrix();targets=[]
  kin(m,d);blend=float(np.clip((f-settings['approach_start'])/(settings['contact_frame']-settings['approach_start']),0,1));blend=blend*blend*(3-2*blend)
  for hand,side in zip(hands,[-1,1]):
   off=offset*np.array([1,-1 if side==1 else 1,1]);point=objects['position'][f]+R@np.array([side*.07,dims[1]/2,dims[2]/2-.009]);current=d.xpos[hand]+d.xmat[hand].reshape(3,3)@off;current_R=d.xmat[hand].reshape(3,3).copy();desired=R@np.column_stack(([0,0,-1],[0,side,0],[side,0,0]));rotation=Rotation.from_rotvec(Rotation.from_matrix(desired@current_R.T).as_rotvec()*blend).as_matrix()@current_R
   targets.append((hand,off,current*(1-blend)+point*blend,rotation))
  if full and f:d.qpos[:]=q[f-1]
  for it in range(150):
   kin(m,d);A=[];e=[]
   for body,off,target,rot in [(feet[i],np.zeros(3),fp[i],fr[i]) for i in range(2)]+targets:
    point=d.xpos[body]+d.xmat[body].reshape(3,3)@off;mujoco.mj_jac(m,d,jp,jr,point,body);A.extend(jp[:,active]*100);e.extend((target-point)*100);A.extend(jr[:,active]*4);e.extend(Rotation.from_matrix(rot@d.xmat[body].reshape(3,3).T).as_rotvec()*4)
   lower=np.full(dim,-.08);upper=-lower;lower[:3]=-.02;upper[:3]=.02
   for k,j in enumerate(joints,6):lower[k]=max(lower[k],m.jnt_range[j,0]-d.qpos[m.jnt_qposadr[j]]);upper[k]=min(upper[k],m.jnt_range[j,1]-d.qpos[m.jnt_qposadr[j]])
   step=lsq_linear(np.vstack([A,np.eye(dim)*.1]),np.r_[e,np.zeros(dim)],bounds=(lower,upper),method='bvls').x;velocity=np.zeros(m.nv);velocity[active]=step;mujoco.mj_integratePos(m,d.qpos,velocity,1)
   if np.linalg.norm(e)<.01:break
  q[f]=d.qpos;kin(m,d);errors=[float(np.linalg.norm(d.xpos[h]+d.xmat[h].reshape(3,3)@off-target)) for h,off,target,rot in targets];rows.append(dict(frame=f,hand_errors_m=errors,foot_error_m=float(np.linalg.norm(d.xpos[feet]-fp,axis=1).max())))
 settings['prepared_bilateral_approach']=True;write(dst/'manual_path_edits.json',settings)
 motion.update(qpos=q,joint_positions=q[:,7:],root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7]);np.savez(dst/'g1_motion.npz',**motion);write(dst/'bilateral_seed_diagnostic.json',dict(collision_validated=False,frames=rows,max_joint_step_deg=float(np.rad2deg(np.abs(np.diff(q[:,7:],axis=0)).max()))));print(json.dumps(rows[-2:]),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--clip',type=int,required=True);p.add_argument('--full',action='store_true');a=p.parse_args();run(a.clip,a.full)
