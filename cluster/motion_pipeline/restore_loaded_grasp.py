"""Expose a body obstruction hidden by an arm-only grasp compromise.

Restore an attributed rigid-object wrist frame without collision penalties,
preserving the tested fingers and every pose outside its declared interval.
This diagnostic is not promoted: its exact geometry identifies whether the
supported-body layer is needed after documented arm-only attempts.
"""
import argparse,copy,json,subprocess
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import audit
from .native_hand_bounds import planning_bounds

p=argparse.ArgumentParser(description=__doc__)
for k in ['worker','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--complete-trajectory',action='store_true',help='Restore the attributed dense opening/withdrawal wrist path too; remains an unqualified geometry diagnostic')
a=p.parse_args();receipt=a.worker/'report.json';prior=json.loads(receipt.read_text());assert prior['complete']
refs=a.worker/'references';manifest=json.loads((refs/'manifest.json').read_text());assert len(manifest['clips'])==1
c=manifest['clips'][0];lock=c['grasp_posture_lock'];first,last=lock['interval_frames'];dense=None
relative=lock.get('object_relative_wrist')
if lock.get('from_grasp_targets'):
 spec=c['grasp_motion_targets'];assert digest(spec['path'])==spec['sha256'];dense=np.load(spec['path'])
 with np.load(refs/c['reference']) as z:pose=z['object_pose_wxyz'][first].copy()
 basis=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix()
 relative={s:dict(position_object=(basis.T@(dense[s+'_position_world'][first]-pose[:3])).tolist(),rotation_object=(basis.T@dense[s+'_rotation_world'][first]).tolist()) for s in c['active_hands']}
elif relative is None:raise ValueError('No attributed rigid or dense loaded-grasp target')
if dense is not None:
 metadata=json.loads(Path(c['grasp_motion_targets']['metadata']).read_text())
 # A supported root repair also moves the open-hand approach. Waiting until
 # wrist arrival to restore it leaves that approach displaced and creates a
 # discontinuity precisely when acquisition begins. Dense targets already
 # preserve the attributed approach, so fit them from the first frame.
 first=0
model=RegisteredModel(refs,c);clock,Q,O,names=model.load();source=Q.copy()
if a.complete_trajectory:
 assert dense is not None,'Complete restoration requires attributed dense targets'
 last=len(Q)-1
file=a.worker/'states'/(c['clip']+'_candidate.npz')
with np.load(file) as z:
 for k,v in [('time',clock),('qpos',Q),('object_pose_wxyz',O),('joint_names',names)]:np.testing.assert_array_equal(z[k],v)
finger_revision=None
if dense is not None:
 # Restore the attributed physical grasp too. A failed clearance pass can
 # change the approach by tenths of a radian or use a loaded tolerance that
 # no longer reproduces the screened grip. Native commandable bounds remain
 # authoritative; virtual preload is added only by the separate motor export.
 if c.get('finger_motor_reference'):
  # Older physical fitting outputs retained inherited motor metadata even
  # after replacing the controller channel with physical poses. Accept that
  # legacy form only with exact channel equality; real motor exports still
  # fail this guard and cannot be reinterpreted as physical coordinates.
  with np.load(refs/c['reference']) as z:np.testing.assert_array_equal(z['finger_joint_positions'],z['finger_physical_joint_positions'])
  c=copy.deepcopy(c);c.setdefault('superseded_finger_motor_references',[]).append(dict(reason='Legacy physical-fit metadata corrected after bitwise physical/controller channel parity check; source file unchanged',evidence=c.pop('finger_motor_reference')))
  manifest=copy.deepcopy(manifest);manifest['clips'][0]=c
 bounds_f=planning_bounds(model,names[29:]);desired=np.clip(dense['finger_physical_target'],bounds_f[:,0],bounds_f[:,1])
 mask=np.array([any(n.startswith(s+'_') for s in c['active_hands']) for n in names[29:]])
 Q[:,36+np.flatnonzero(mask)]=desired[:,mask]
 finger_revision=dict(from_dense_physical_targets=True,native_bounds_applied=True,interval_frames=[0,len(Q)-1],maximum_change_rad=float(abs(Q[:,36:]-source[:,36:]).max()),complete_opening_curve_restored=True)
allow_waist=any(n.startswith('waist_') for n in c.get('local_repair_dofs',[]))
cols=np.array([7+j for j,n in enumerate(names) if (any(n.startswith(s+'_') for s in relative) and any(k in n for k in ['shoulder','elbow','wrist'])) or (allow_waist and n.startswith('waist_'))])
joints=np.array([model.m.joint(names[j-7]).id for j in cols]);dofs=model.m.jnt_dofadr[joints];bounds=model.m.jnt_range[joints]
objects=Rotation.from_quat(O[:,[4,5,6,3]]).as_matrix();maximum_position=maximum_angle=0.
for i in range(first,last+1):
 u=np.clip((clock[i]-clock[first])/.3,0,1);u=u*u*u*(10+u*(-15+6*u))
 goals={}
 model.pose(source[i],O[i],names,collisions=False)
 for side,r in relative.items():
  b=model.m.body(side+'_wrist_yaw_link').id;position=model.R@model.d.xpos[b]+model.t;basis=model.R@model.d.xmat[b].reshape(3,3)
  target=O[i,:3]+objects[i]@np.array(r['position_object']);B=objects[i]@np.array(r['rotation_object'])
  if dense is not None:
   target=dense[side+'_position_world'][i];B=dense[side+'_rotation_world'][i];position=target;basis=B
  goals[b]=(model.R.T@((1-u)*position+u*target-model.t),model.R.T@(Rotation.from_rotvec(u*Rotation.from_matrix(B@basis.T).as_rotvec()).as_matrix()@basis))
 def value(v,jac=False):
  q=source[i].copy();q[cols]=v;q[36:]=Q[i,36:];model.pose(q,O[i],names,collisions=False);rows=[]
  for b,(position,basis) in goals.items():
   if jac:
    P,A=np.zeros((2,3,model.m.nv));mj.mj_jacBody(model.m,model.d,P,A,b);rows.extend([1000*P[:,dofs],-100*A[:,dofs]])
   else:rows.extend([1000*(model.d.xpos[b]-position),100*Rotation.from_matrix(basis@model.d.xmat[b].reshape(3,3).T).as_rotvec()])
  rows.append(.001*np.eye(len(v)) if jac else .001*(v-source[i,cols]))
  return np.vstack(rows) if jac else np.concatenate(rows)
 previous=Q[i-1,cols] if i else source[0,cols]
 lo=np.maximum(bounds[:,0]+1e-8,previous-7.2/30);hi=np.minimum(bounds[:,1]-1e-8,previous+7.2/30);assert np.all(lo<hi)
 fit=least_squares(value,np.clip(source[i,cols],lo+1e-9,hi-1e-9),jac=lambda v:value(v,True),bounds=(lo,hi),max_nfev=100,ftol=1e-11,xtol=1e-11,gtol=1e-11)
 Q[i,cols]=fit.x;value(fit.x)
 for b,(position,basis) in goals.items():
  maximum_position=max(maximum_position,float(np.linalg.norm(model.d.xpos[b]-position)))
  maximum_angle=max(maximum_angle,float(Rotation.from_matrix(basis@model.d.xmat[b].reshape(3,3).T).magnitude()))
np.testing.assert_array_equal(Q[:first,:36],source[:first,:36]);np.testing.assert_array_equal(Q[last+1:,:36],source[last+1:,:36]);np.testing.assert_array_equal(Q[:,:7],source[:,:7])
if finger_revision is None:np.testing.assert_array_equal(Q[:,36:],source[:,36:])
a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir();metrics={}
for label,V in [('parent',source),('candidate',Q)]:
 metrics[label]=audit(model,clock,V,O,names,True);np.savez(states/(c['clip']+'_'+label+'.npz'),time=clock,qpos=V,object_pose_wxyz=O,joint_names=np.array(names))
with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
data['body_joint_positions']=Q[:,7:36];data['finger_joint_positions']=Q[:,36:];np.savez(outrefs/c['reference'],**data)
if 'finger_physical_joint_positions' in data:
 data['finger_physical_joint_positions']=Q[:,36:].copy();np.savez(outrefs/c['reference'],**data)
evidence=dict(source_worker=str(a.worker.resolve()),source_report_sha256=digest(receipt),source_candidate_sha256=digest(file),interval_frames=[first,last],maximum_wrist_position_error_m=maximum_position,maximum_wrist_orientation_error_rad=maximum_angle,fingers_bitwise_fixed=finger_revision is None,finger_restoration=finger_revision,root_bitwise_fixed=True,requires_supported_body_clearance=True)
evidence['complete_dense_trajectory_restored']=a.complete_trajectory
new=copy.deepcopy(manifest);new['clips'][0].update(reference_sha256=digest(outrefs/c['reference']),rigid_grasp_restoration=evidence)
new['clips'][0]['grasp_posture_lock']['object_relative_wrist']=relative
if finger_revision:new['clips'][0]['grasp_posture_lock']['tolerance_rad']=0.
(outrefs/'manifest.json').write_text(json.dumps(new,indent=2));report=dict(complete=True,accepted=False,executable=False,training_gate_passed=False,method=__doc__,comparison_parent='initialization candidate',revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),calibration=c['kinematic_calibration'],initialization=dict(path=str(file.resolve()),sha256=digest(file)),rigid_grasp_restoration=evidence,optimization_joint_names=[names[j-7] for j in cols]+(names[29:] if finger_revision else []),clips=[dict(clip=c['clip'],metrics=metrics)])
(a.output/'report.json').write_text(json.dumps(report,indent=2));print('RIGID_GRASP_RESTORED',maximum_position,maximum_angle,metrics['candidate']['collision_240hz']['maximum_depth_m'])
