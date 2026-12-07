"""Refine both articulated finger sets on the actual crate with load margin.

Object, scene, friction and per-hand force limits stay fixed. Small arm changes
allow a wrist adjustment of at most 2 cm / 0.25 rad. The result
is an isolated grasp candidate requiring whole-body and trajectory validation.
"""
import argparse,json
from pathlib import Path
import numpy as np,mujoco
from scipy.optimize import minimize,linprog
from fit_demo_dreamcontrol_hands import kin
from demo_box_separation import stable_contacts
from demo_grasp_contacts import wrench_contacts

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame',type=int,required=True);p.add_argument('--initial-candidate',type=Path);a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=False)
m=mujoco.MjModel.from_xml_path(str(a.source/'scene.xml'));m.opt.disableflags=0;m.geom_margin[:]=.003;d=mujoco.MjData(m);d.qpos[:]=np.load(a.source/'g1_motion.npz')['qpos'][a.frame];o=np.load(a.source/'object_motion.npz');d.mocap_pos[0]=o['position'][a.frame];d.mocap_quat[0]=o['quaternion_wxyz'][a.frame];kin(m,d)
oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object');finger_joints=list(range(23,30))+list(range(37,44))
arm_joints=[j for j in range(m.njnt) if any(s in (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) or '') for s in ['shoulder','elbow','wrist'])]
joints=finger_joints+arm_joints;adr=m.jnt_qposadr[joints];seed=d.qpos[adr].copy();limits=m.jnt_range[joints].copy();limits[14:,0]=np.maximum(limits[14:,0],seed[14:]-.1);limits[14:,1]=np.minimum(limits[14:,1],seed[14:]+.1);bounds=list(map(tuple,limits))
wrists=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,s+'_wrist_yaw_link') for s in ['left','right']];wrist_origin=d.xpos[wrists].copy();wrist_rotations=d.xmat[wrists].reshape(2,3,3).copy()
from scipy.spatial.transform import Rotation
def wrist_margins():
 return np.r_[.02-np.linalg.norm(d.xpos[wrists]-wrist_origin,axis=1),.25-Rotation.from_matrix(d.xmat[wrists].reshape(2,3,3)@wrist_rotations.transpose(0,2,1)).magnitude()]
rails=[max([g for g in range(m.ngeom) if m.geom_bodyid[g]==oid and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX and m.geom_size[g,1]>.1 and sign*m.geom_pos[g,0]>0],key=lambda g:m.geom_pos[g,2]) for sign in [1,-1]]
groups=[]
for side in ['left','right']:
 for digit in ['thumb','index','middle']:
  groups.append([g for g in range(m.ngeom) if m.geom_contype[g] and (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])) or '').startswith(side+'_hand_'+digit)])
best=float('inf');calls=0
def measure(x):
 d.qpos[adr]=x;kin(m,d);gaps=[];columns=[];sides=[]
 for i,group in enumerate(groups):
  rail=rails[i//3];options=[]
  for g in group:
   pts=np.zeros(6);gap=float(mujoco.mj_geomDistance(m,d,g,rail,1.,pts));options.append((gap,pts))
  gap,pts=min(options,key=lambda t:t[0]);gaps.append(gap);R=d.geom_xmat[rail].reshape(3,3);size=m.geom_size[rail];surfaces=[]
  for point in pts.reshape(2,3):
   local=R.T@(point-d.geom_xpos[rail]);axis=int(np.argmin(np.abs(np.abs(local)-size)));normal=np.zeros(3);normal[axis]=1 if local[axis]>=0 else -1;surfaces.append((abs(abs(local[axis])-size[axis]),point,-R@normal))
  _,point,normal=min(surfaces,key=lambda t:t[0]);t=np.cross(normal,[0,0,1] if abs(normal[2])<.9 else [1,0,0]);t/=np.linalg.norm(t);u=np.cross(normal,t)
  for tangent in [t,-t,u,-u]:
   force=normal+.5*tangent;columns.append(np.r_[force,np.cross(point-d.xipos[oid],force)]);sides.append(i//3)
 # Use exactly the audit's contacts, endpoint ordering and edge normals.
 # The earlier rail-face approximation could predict support not present in
 # the audit, especially for zero-gap or edge contacts.
 columns,sides,_=wrench_contacts(m,d,oid)
 W=np.array(columns).T if columns else np.empty((6,0));n=W.shape[1];hand_bounds=np.array([[float(s==side) for s in sides] for side in [0,1]]);desired=np.r_[-1.15*m.body_mass[oid]*m.opt.gravity,[0.,0.,0.]]
 # Match the independent audit: a digit farther than 1 mm cannot supply
 # support force. Otherwise a detached finger falsely improves load capacity.
 force_bounds=[(0,None)]*(n+12)
 fit=linprog(np.r_[np.zeros(n),[1,1,1,30,30,30],[1,1,1,30,30,30]],A_ub=np.c_[hand_bounds,np.zeros((2,12))],b_ub=[50,50],A_eq=np.c_[W,np.eye(6),-np.eye(6)],b_eq=desired,bounds=force_bounds,method='highs')
 depth=max([max(0.,-float(c.dist)) for c in stable_contacts(m,d)]+[max(0.,-min(gaps))]);return np.array(gaps),depth,float(fit.fun) if fit.success else 1e3
def cost(x):
 global calls,best
 gaps,depth,residual=measure(x);score=1e6*np.sum((gaps-.0003)**2)+1e9*(depth**2+np.sum(np.maximum(5e-5-gaps,0)**2))+1e3*residual**2+.001*np.sum((x-seed)**2)+1e7*np.minimum(wrist_margins(),0).dot(np.minimum(wrist_margins(),0));calls+=1
 if score<best:
  best=score;row=dict(frame=a.frame,source=str(a.source),score=float(score),digit_gaps_m=gaps.tolist(),max_penetration_m=depth,load_margin_factor=1.15,static_margin_residual=residual,candidate_only=True)
  R=d.xmat[oid].reshape(3,3)
  for side,start in [('left',0),('right',7)]:
   w=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,side+'_wrist_yaw_link');row[side]=dict(wrist_position_in_object=(R.T@(d.xpos[w]-d.xpos[oid])).tolist(),wrist_rotation_in_object=(R.T@d.xmat[w].reshape(3,3)).tolist(),finger_qpos=x[start:start+7].tolist())
  row.update(search_qpos=x.tolist(),search_joint_ids=joints,wrist_margins=wrist_margins().tolist())
  (a.destination/'best_candidate.json').write_text(json.dumps(row,indent=2))
 if calls%100==0:print('GRASP',calls,best,flush=True)
 return score
lower,upper=np.array(bounds).T;rng=np.random.default_rng(261)
starts=[seed]+[np.clip(seed+rng.normal(0,.15,len(seed))*(upper-lower),lower,upper) for _ in range(3)]
if a.initial_candidate:
 prior=json.loads(a.initial_candidate.read_text())
 if Path(prior['source']).resolve()!=a.source.resolve() or prior['frame']!=a.frame:raise ValueError('Grasp seed has different source/frame')
 warm=seed.copy();warm[:14]=np.r_[prior['left']['finger_qpos'],prior['right']['finger_qpos']]
 if 'search_joint_ids' in prior:
  values=dict(zip(prior['search_joint_ids'],prior['search_qpos']))
  warm=np.array([values.get(j,x) for j,x in zip(joints,warm)])
 starts.insert(0,np.clip(warm,lower,upper))
searches=[]
for start in starts:
 fit=minimize(lambda x:cost(x)/1e4,start,method='Powell',bounds=bounds,options=dict(maxiter=80,maxfev=3000,ftol=1e-10,xtol=1e-7))
 searches.append(dict(success=bool(fit.success),evaluations=int(fit.nfev),score=float(fit.fun)))
(a.destination/'search_receipt.json').write_text(json.dumps(dict(seed=261,starts=len(starts),bounds=bounds,searches=searches,wrist_translation_limit_m=.02,wrist_rotation_limit_rad=.25,force_limits_unchanged=True),indent=2))
saved=json.loads((a.destination/'best_candidate.json').read_text());start=np.array(saved['search_qpos'])
def physical_constraints(x):
 gaps,depth,residual=measure(x)
 # Keep adjacent finger links slightly separated, rather than landing on
 # a zero-distance plateau whose sign can flip in the independent audit.
 hand_distances=[]
 for contact in stable_contacts(m,d):
  names=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])) or '' for g in [contact.geom1,contact.geom2]]
  if all('_hand_' in name for name in names):hand_distances.append(float(contact.dist))
 hand_clearance=min(hand_distances,default=.003)
 return np.r_[1000*(1e-10-depth),1000*(hand_clearance-1e-5),1000*(.001-gaps),1000*(gaps-5e-5),1e-6-residual,1000*wrist_margins()]
polish=minimize(lambda x:(float((x-start)@(x-start)),2*(x-start)),start,jac=True,bounds=bounds,
 constraints=[dict(type='ineq',fun=physical_constraints)],method='SLSQP',options=dict(maxiter=120,ftol=1e-12))
gaps,depth,residual=measure(polish.x);feasible=bool(depth<=1e-8 and min(gaps)>=5e-5 and max(gaps)<=.001 and residual<=1e-6 and min(wrist_margins())>=0)
# Preserve the constrained iterate even when the optional load margin fails.
# This is evidence, never a pass: independent geometry/support audits still gate use.
polished=dict(saved)
polished.update(max_penetration_m=depth,digit_gaps_m=gaps.tolist(),static_margin_residual=residual,physical_polish_feasible=feasible,search_qpos=polish.x.tolist(),wrist_margins=wrist_margins().tolist())
R=d.xmat[oid].reshape(3,3)
for side,start in [('left',0),('right',7)]:
 w=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,side+'_wrist_yaw_link')
 polished[side]=dict(wrist_position_in_object=(R.T@(d.xpos[w]-d.xpos[oid])).tolist(),wrist_rotation_in_object=(R.T@d.xmat[w].reshape(3,3)).tolist(),finger_qpos=polish.x[start:start+7].tolist())
(a.destination/'polished_candidate.json').write_text(json.dumps(polished,indent=2))
if feasible:
 best=float('inf');cost(polish.x)
(a.destination/'completion.json').write_text(json.dumps(dict(optimizer_success=bool(fit.success),message=fit.message,evaluations=calls,best_score=best,physical_polish_feasible=feasible,polish_penetration_m=depth,polish_digit_gaps_m=gaps.tolist(),polish_load_residual=residual,wholebody_not_checked=True),indent=2));print('CRATE_GRASP_SEARCH_COMPLETE',flush=True)
