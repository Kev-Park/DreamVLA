"""Collision projection with explicit bottle-grasp preservation for clip03."""
import argparse,shutil,json
from pathlib import Path
import numpy as np,mujoco
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import kin,belongs,write

def run(source,dst):
 dst.mkdir(parents=True,exist_ok=False)
 for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json']:
  if (source/name).exists():shutil.copy2(source/name,dst/name)
 (dst/'environment').symlink_to((source/'environment').resolve(),target_is_directory=True);shutil.copy2(source.parent/'shared_scene.json',dst.parent/'shared_scene.json');shutil.copy2(__file__,dst/'projection_source.py')
 m=mujoco.MjModel.from_xml_path(str(dst/'scene.xml'));m.opt.disableflags=0;m.geom_margin[:]=.006;m.pair_margin[:]=.006;d=mujoco.MjData(m)
 motion=dict(np.load(dst/'g1_motion.npz'));obj=dict(np.load(dst/'object_motion.npz'));q=motion['qpos'].copy();op=obj['position'].copy();original=op.copy();n=len(q)
 pelvis=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'pelvis');oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object');robot=[belongs(m,int(b),pelvis) for b in m.geom_bodyid]
 fixed_left=(source/'manual_path_edits.json').exists() and json.loads((source/'manual_path_edits.json').read_text()).get('unused_left_arm_rest_pose',False)
 joints=[j for j in range(13,m.njnt) if not(fixed_left and 16<=j<=29) and j<37]
 qi=np.array([m.jnt_qposadr[j] for j in joints]);vi=np.array([m.jnt_dofadr[j] for j in joints]);dim=len(qi)+3;j1=np.zeros((3,m.nv));j2=j1.copy()
 low=m.jnt_range[joints,0];high=m.jnt_range[joints,1]
 wrist=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'right_wrist_yaw_link')
 direction=np.array([-.8115167,.58432922,0.]);desired_R=np.column_stack((direction,np.cross([0,0,1],direction),[0,0,1]))
 def grasp(f):
  if f<140:return np.empty((0,dim)),np.empty(0)
  R=d.xmat[wrist].reshape(3,3);point=d.xpos[wrist]+R@np.array([.15,.09,0.])
  mujoco.mj_jac(m,d,j1,j2,point,wrist)
  return np.vstack([np.c_[j1[:,vi],-np.eye(3)],np.c_[j2[:,vi],np.zeros((3,3))]]),np.r_[d.mocap_pos[0]+[0,0,.04]-point,Rotation.from_matrix(desired_R@R.T).as_rotvec()]

 def constraints():
  J=[];gap=[];worst=0
  for c in d.contact:
   b1=int(m.geom_bodyid[c.geom1]);b2=int(m.geom_bodyid[c.geom2])
   if not(robot[c.geom1] or robot[c.geom2] or b1==oid or b2==oid):continue
   if c.dist>=.002:continue
   mujoco.mj_jac(m,d,j1,None,c.pos,b1);mujoco.mj_jac(m,d,j2,None,c.pos,b2);normal=np.array(c.frame[:3]);row=np.r_[normal@(j2-j1)[:,vi],normal*((b2==oid)-(b1==oid))]
   worst=max(worst,-float(c.dist))
   if np.linalg.norm(row)>1e-10:J.append(row);gap.append(.002-c.dist)
  return np.array(J).reshape(-1,dim),np.array(gap),worst
 history=[]
 for sweep in range(4):
  if sweep:
   q[:,qi]=gaussian_filter1d(q[:,qi],1.,axis=0);op=gaussian_filter1d(op,1.,axis=0)
  for f in range(n):
   d.qpos[:]=q[f];d.mocap_pos[0]=op[f];d.mocap_quat[0]=obj['quaternion_wxyz'][f]
   for it in range(100):
    kin(m,d);J,gap,worst=constraints();G,ge=grasp(f)
    if worst<=.00002 and np.linalg.norm(ge)<.0002:break
    if not len(gap) and not len(ge):break
    before_q=d.qpos.copy();before_o=d.mocap_pos[0].copy();cost=float(gap@gap)+float(ge@ge)*10
    lb=np.r_[np.maximum(-.20,low-d.qpos[qi]),np.maximum(-.025,original[f]-.10-d.mocap_pos[0])];ub=np.r_[np.minimum(.20,high-d.qpos[qi]),np.minimum(.025,original[f]+.10-d.mocap_pos[0])]
    weights=np.r_[np.ones(len(qi)),np.full(3,400.)]
    if f<180:lb[-3:]=0;ub[-3:]=0
    result=minimize(lambda x:(.5*np.sum(weights*x*x),weights*x),np.zeros(dim),jac=True,bounds=list(zip(lb,ub)),constraints=[dict(type='ineq',fun=lambda x:J@x-gap,jac=lambda x:J)]+([dict(type='eq',fun=lambda x:G@x-ge,jac=lambda x:G)] if len(ge) else []),method='SLSQP',options=dict(maxiter=50,ftol=1e-9))
    delta=result.x
    if not result.success:delta=np.clip(np.linalg.solve(J.T@J+G.T@G*10+np.diag(weights)*1e-4,J.T@gap+G.T@ge*10),lb,ub)
    accepted=False
    for step in [1.,.5,.25,.125,.0625]:
     d.qpos[:]=before_q;d.qpos[qi]+=delta[:-3]*step;d.mocap_pos[0]=before_o+delta[-3:]*step;kin(m,d);_,newgap,_=constraints();_,newge=grasp(f)
     if float(newgap@newgap)+float(newge@newge)*10<cost-1e-12:accepted=True;break
    if not accepted:d.qpos[:]=before_q;d.mocap_pos[0]=before_o;break
   q[f]=d.qpos;op[f]=d.mocap_pos[0]
  maxdepth=0.;bad=0
  for f in range(n):
   d.qpos[:]=q[f];d.mocap_pos[0]=op[f];d.mocap_quat[0]=obj['quaternion_wxyz'][f];kin(m,d);_,_,depth=constraints();maxdepth=max(maxdepth,depth);bad+=int(depth>.0001)
  grasp_errors=[]
  for f in range(140,n):
   d.qpos[:]=q[f];d.mocap_pos[0]=op[f];kin(m,d);_,ge=grasp(f);grasp_errors.append(float(np.linalg.norm(ge[:3])))
  print('MAX_GRASP_ERROR',max(grasp_errors),flush=True)
  step=float(np.rad2deg(abs(np.diff(q[:,qi],axis=0))).max());item=dict(sweep=sweep,max_penetration_m=maxdepth,frames_over_01mm=bad,max_joint_step_deg=step);history.append(item);print(json.dumps(item),flush=True)
  # Always require independent interpolation audit after projection.
  if maxdepth<=.0001 and step<=3.:break
 positions=[]
 for f in range(n):d.qpos[:]=q[f];kin(m,d);positions.append(d.xpos.copy())
 motion.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:],body_positions=np.array(positions));obj['position']=op;np.savez(dst/'g1_motion.npz',**motion);np.savez(dst/'object_motion.npz',**obj);write(dst/'projection_audit.json',dict(history=history,lower_body_preserved=True,physical_grasp_validated=False,source=str(source)));print('PROJECTION_COMPLETE',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args();run(a.source,a.destination)
