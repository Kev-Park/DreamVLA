"""Small smooth manual clearance edits after full-path visual review."""
from pathlib import Path
import shutil,itertools,json
import numpy as np,mujoco
from scipy.ndimage import gaussian_filter1d
from fit_demo_dreamcontrol_hands import kin,belongs,write
B=Path.home()/'kevin/eval_videos';src=B/'demo_reconstruction_v12_restarm/clip03';dst=B/'demo_reconstruction_v12_polished/clip03';dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json']:shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True);shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
m=mujoco.MjModel.from_xml_path(str(dst/'scene.xml'));m.opt.disableflags=0;d=mujoco.MjData(m);motion=dict(np.load(dst/'g1_motion.npz'));obj=dict(np.load(dst/'object_motion.npz'));q0=motion['qpos'].copy();op0=obj['position'].copy();n=len(q0);p=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'pelvis');oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object');robot=[belongs(m,int(b),p) for b in m.geom_bodyid]
leftpitch=m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,'left_shoulder_pitch_joint')];right=[j for j in range(m.njnt) if (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) or '').startswith('right_') and j>=30];ri=np.array([m.jnt_qposadr[j] for j in right]);rv=np.array([m.jnt_dofadr[j] for j in right]);wrist=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'right_wrist_yaw_link');jac=np.zeros((3,m.nv));velocity=np.zeros(m.nv)
records=[];best=None
for sigma,offset,pitch in itertools.product([1.5,2.5,3.5],[0,.008,.016],[-.03,-.08]):
 q=q0.copy();q[:,ri]=gaussian_filter1d(q[:,ri],sigma,axis=0);q[:,leftpitch]=pitch;op=gaussian_filter1d(op0,1,axis=0)
 bump=np.exp(-((np.arange(n)-213)/14)**2);delta=bump[:,None]*offset*np.array([.58432922,.8115167,0]);op+=delta
 # Move the reaching wrist with the small object clearance edit.
 for f in range(n):
  d.qpos[:]=q[f];kin(m,d);target=d.xpos[wrist]+delta[f]
  for _ in range(4):
   kin(m,d);mujoco.mj_jac(m,d,jac,None,d.xpos[wrist],wrist);J=jac[:,rv];dq=J.T@np.linalg.solve(J@J.T+np.eye(3)*1e-5,target-d.xpos[wrist]);d.qpos[ri]=np.clip(d.qpos[ri]+dq,m.jnt_range[right,0],m.jnt_range[right,1])
  q[f]=d.qpos
 worst=0;bad=0
 for f in range(n):
  for fraction in ([0,.25,.5,.75] if f<n-1 else [0]):
   d.qpos[:]=q[f]
   if fraction:mujoco.mj_differentiatePos(m,velocity,1,q[f],q[f+1]);mujoco.mj_integratePos(m,d.qpos,velocity,fraction)
   d.mocap_pos[0]=(1-fraction)*op[f]+fraction*op[min(f+1,n-1)];d.mocap_quat[0]=obj['quaternion_wxyz'][f];kin(m,d);depth=0
   for c in d.contact:
    if robot[c.geom1] or robot[c.geom2] or m.geom_bodyid[c.geom1]==oid or m.geom_bodyid[c.geom2]==oid:depth=max(depth,-float(c.dist))
   worst=max(worst,depth);bad+=int(depth>.0001)
 step=float(np.rad2deg(abs(np.diff(q[:,7:],axis=0))).max());item=dict(sigma=sigma,object_clearance_offset_m=offset,left_shoulder_pitch=pitch,max_depth_m=worst,bad_samples=bad,max_joint_step_deg=step);records.append(item);print(item,flush=True)
 rank=(bad>0,bad,worst,step,offset)
 if best is None or rank<best[0]:best=(rank,q.copy(),op.copy(),item)
_,q,op,item=best;positions=[]
for pose in q:d.qpos[:]=pose;kin(m,d);positions.append(d.xpos.copy())
motion.update(qpos=q,joint_positions=q[:,7:],body_positions=np.array(positions));obj['position']=op;np.savez(dst/'g1_motion.npz',**motion);np.savez(dst/'object_motion.npz',**obj);write(dst/'polish_review.json',dict(selected=item,candidates=records,physical_grasp_validated=False));print('POLISH_COMPLETE',item,flush=True)
