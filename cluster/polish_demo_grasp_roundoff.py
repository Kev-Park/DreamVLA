"""Bounded isolated finger adjustments for sub-micrometer collision residuals."""
import argparse,json,shutil
from pathlib import Path
import mujoco,numpy as np
from scipy.optimize import linprog
from fit_demo_dreamcontrol_hands import kin,belongs
from demo_box_separation import stable_contacts
from demo_grasp_contacts import wrench_contacts
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame',type=int,required=True);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();m=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));m.opt.disableflags=0;d=mujoco.MjData(m)
motion=dict(np.load(src/'g1_motion.npz'));obj=np.load(src/'object_motion.npz');original=motion['qpos'][a.frame].copy();d.mocap_pos[0]=obj['position'][a.frame];d.mocap_quat[0]=obj['quaternion_wxyz'][a.frame]
oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object');pelvis=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'pelvis');robot=[belongs(m,int(b),pelvis) for b in m.geom_bodyid]
def depth(q):
 d.qpos[:]=q;kin(m,d)
 return max([0.]+[-float(c.dist) for c in stable_contacts(m,d) if robot[c.geom1] or robot[c.geom2] or oid in [m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]]])
before=depth(original)
if before>1e-6:raise ValueError('This bounded numerical polish is not a repair for visible penetration')
def supports():
 columns,sides,_=wrench_contacts(m,d,oid)
 if not columns:return False
 W=np.array(columns).T;bounds=np.array([[s==side for s in sides] for side in [0,1]],float)
 fit=linprog(np.ones(len(columns)),A_ub=bounds,b_ub=[50.,50.],A_eq=W,b_eq=np.r_[-m.body_mass[oid]*m.opt.gravity,[0.,0.,0.]],bounds=(0,None),method='highs')
 return bool(fit.success)
selected=None
for magnitude in [1e-6,3e-6,1e-5,3e-5,1e-4]:
 for joint in list(range(23,30))+list(range(37,44)):
  for sign in [-1,1]:
   q=original.copy();adr=m.jnt_qposadr[joint];q[adr]+=sign*magnitude
   if not m.jnt_range[joint,0]<=q[adr]<=m.jnt_range[joint,1]:continue
   after=depth(q)
   if after<=1e-8 and supports():selected=(q,joint,sign*magnitude,after);break
  if selected:break
 if selected:break
if selected is None:raise RuntimeError('No bounded geometry-and-gravity-feasible finger adjustment found')
q,joint,change,after=selected;dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','object_motion.npz','hand_model.json','manual_path_edits.json','object_scene_audit.json']:
 if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True)
if (src.parent/'shared_scene.json').exists():shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
motion['qpos'][a.frame]=q;motion.update(root_translation=motion['qpos'][:,:3],root_quaternion_wxyz=motion['qpos'][:,3:7],joint_positions=motion['qpos'][:,7:]);motion.pop('body_positions',None);np.savez(dst/'g1_motion.npz',**motion)
grasp={};R=d.xmat[oid].reshape(3,3)
for side,start in [('left',23),('right',37)]:
 w=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,side+'_wrist_yaw_link');grasp[side]=dict(wrist_position_in_object=(R.T@(d.xpos[w]-d.xpos[oid])).tolist(),wrist_rotation_in_object=(R.T@d.xmat[w].reshape(3,3)).tolist(),finger_qpos=q[m.jnt_qposadr[list(range(start,start+7))]].tolist())
(dst/'bimanual_grasp_candidate.json').write_text(json.dumps(grasp,indent=2));settings=json.loads((dst/'manual_path_edits.json').read_text());settings['bimanual_grasp_candidate']=str(dst/'bimanual_grasp_candidate.json');(dst/'manual_path_edits.json').write_text(json.dumps(settings,indent=2))
report=dict(source=str(src),frame=a.frame,joint=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,joint),change_rad=change,before_penetration_m=before,after_penetration_m=after,gravity_feasible=True,candidate_only=True,independent_audit_required=True)
(dst/'roundoff_polish.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
