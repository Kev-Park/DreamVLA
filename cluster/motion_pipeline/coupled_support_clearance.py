"""Coupled reference candidate: fixed feet, source wrists, native FK and clearance.

The parent is always the immutable original reference. A separately attributed
reviewed seed is only an optimizer initialization. No policy or task scoring.
"""
import argparse,copy,json,subprocess,time,sys
from pathlib import Path
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation,Slerp
from scipy.sparse import block_diag,coo_matrix,vstack,kron,diags,eye
from .reference_diagnostics import RegisteredModel,digest
from .repair_reference_support import wrists
from .stance_lock import audit,increment,temporal_cost


class Problem:
 def __init__(self,model,parent,seed,objects,names,targets):
  self.model=model;self.m,self.d=model.m,model.d;self.parent=parent;self.seed=seed;self.objects=objects;self.names=names
  self.targets=targets
  # Contact clearance may require small finger changes too. Freezing the task
  # fingers preserved abrupt corrections in older seeds and forced the body to
  # compensate. Keep their source pose as a soft target instead.
  selected=list(range(len(names)))
  self.indices=np.r_[0,1,2,7+np.array(selected)];self.k=len(self.indices)
  self.joints=np.array([self.m.joint(names[i]).id for i in selected])
  self.dofs=self.m.jnt_dofadr[self.joints];self.pairs=set()
  self.low=np.c_[parent[:,:3]-[.04,.04,.06],np.tile(self.m.jnt_range[self.joints,0],(len(parent),1))]
  self.high=np.c_[parent[:,:3]+[.04,.04,.02],np.tile(self.m.jnt_range[self.joints,1],(len(parent),1))]
  self.anchor={}
  model.pose(seed[0],objects[0],names,collisions=False)
  for s,b in model.ankles.items():self.anchor[b]=(self.d.xpos[b].copy(),self.d.xmat[b].reshape(3,3).copy())
  self.reg=np.r_[.003,.003,.003,[.00003 if '_hand_' in names[i] else .0015 if 'waist' in names[i] or any(t in names[i] for t in ['hip','knee','ankle']) else .0003 for i in selected]]
  self.reg*=.2
  self.fingers=np.array(['_hand_' in names[i] for i in selected])
  self.reg[3:][self.fingers]=.003
  self.clock=np.arange(len(parent))/30
  self.rootrot=Slerp(self.clock,Rotation.from_quat(seed[:,[4,5,6,3]]))
  self.objrot=Slerp(self.clock,Rotation.from_quat(objects[:,[4,5,6,3]]))
  self.dense=set()
  scale=np.r_[np.full(3,10.),np.ones(self.k-3)]
  self.temporal=[]
  self.derivatives=[]
  for order,amount in [(1,.01),(2,.04),(3,.08)]:
   coeff=np.diff(np.eye(order+1),n=order,axis=0)[0]
   D=diags(coeff,np.arange(order+1),shape=(len(parent)-order,len(parent)))
   self.temporal.append((kron(D,diags(scale),format='csr')*amount,order))
   if order<3:
    self.derivatives.append(kron(D,eye(self.k),format='csr')*30**order)
  # Leave headroom because these are soft penalties, not exact inequalities.
  self.velocity_limit=np.r_[np.full(3,.6),np.where(self.fingers,2.8,7.5)]
  self.acceleration_limit=np.r_[np.full(3,10.),np.where(self.fingers,85.,240.)]

 def pose(self,v,i):
  q=self.seed[i].copy();q[self.indices]=v;self.model.pose(q,self.objects[i],self.names,collisions=False);return q

 def spatial(self,body,point=None):
  P,A=np.zeros((2,3,self.m.nv))
  if point is None:mj.mj_jacBody(self.m,self.d,P,A,body)
  else:mj.mj_jac(self.m,self.d,P,A,point,body)
  root=self.model.R.T if self.model.belongs(body,self.model.root) else np.zeros((3,3))
  return np.c_[root,P[:,self.dofs]],np.c_[np.zeros((3,3)),A[:,self.dofs]]

 def margin(self,ga,gb):
  kinds=[self.model.kinds[g] for g in [ga,gb]]
  bodies=[self.m.body(self.m.geom_bodyid[g]).name for g in [ga,gb]]
  if 'room' in kinds and any('ankle' in n for n in bodies):return .00015
  if 'object' in kinds and any(any(n.startswith(s+'_') and ('hand' in n or 'wrist' in n) for s in self.model.clip['active_hands']) for n in bodies):return .00015
  # A 2 mm margin at articulated self-contact pairs proved incompatible with
  # otherwise valid support poses. Use a positive 0.15 mm clearance and audit
  # the entire interpolation independently, without disabling any collider.
  return .00015

 def value(self,v,i,jacobian=False):
  self.pose(v,i);rows=[];jac=[]
  for b,(p,B) in self.anchor.items():
   P,A=self.spatial(b);rows.extend([10*(p-self.d.xpos[b]),Rotation.from_matrix(B@self.d.xmat[b].reshape(3,3).T).as_rotvec()])
   jac.extend([-10*P,-A])
  for side in self.targets:
   b=self.m.body(side+'_wrist_yaw_link').id;p,B=self.targets[side][i];P,A=self.spatial(b)
   w=2. if side in self.model.clip['active_hands'] else .2
   rows.extend([w*(p-self.d.xpos[b]),w*.1*Rotation.from_matrix(B@self.d.xmat[b].reshape(3,3).T).as_rotvec()]);jac.extend([-w*P,-w*.1*A])
  target=self.seed[i,self.indices].copy()
  target[3:][self.fingers]=self.parent[i,self.indices][3:][self.fingers]
  rows.append(self.reg*(v-target));jac.append(np.diag(self.reg))
  for ga,gb in sorted(self.pairs):
   points=np.zeros(6);gap=mj.mj_geomDistance(self.m,self.d,ga,gb,.04,points)
   margin=self.margin(ga,gb);rows.append(np.array([100*min(0.,gap-margin)]))
   grad=np.zeros(self.k)
   if gap<margin and abs(gap)>1e-9:
    n=(points[3:]-points[:3])/gap
    if n@(self.d.geom_xpos[gb]-self.d.geom_xpos[ga])<0:n=-n
    Pa,_=self.spatial(int(self.m.geom_bodyid[ga]),points[:3]);Pb,_=self.spatial(int(self.m.geom_bodyid[gb]),points[3:]);grad=100*n@(Pb-Pa)
   jac.append(grad[None,:])
  return np.vstack(jac) if jacobian else np.concatenate(rows)

 def add_collisions(self,Q):
  before=len(self.pairs)
  for i,row in enumerate(Q):
   self.model.pose(row,self.objects[i],self.names)
   for c in self.d.contact:
    if c.dist < -1e-6:
     ga,gb=int(c.geom1),int(c.geom2)
     if 'robot' in [self.model.kinds[ga],self.model.kinds[gb]]:self.pairs.add((ga,gb))
  return len(self.pairs)-before

 def dense_pose(self,Q,i,u):
  stamp=(i+u)/30;row=(1-u)*self.seed[i]+u*self.seed[i+1]
  row[self.indices]=(1-u)*Q[i,self.indices]+u*Q[i+1,self.indices]
  row[3:7]=self.rootrot(stamp).as_quat()[[3,0,1,2]]
  obj=(1-u)*self.objects[i]+u*self.objects[i+1];obj[3:]=self.objrot(stamp).as_quat()[[3,0,1,2]]
  self.model.pose(row,obj,self.names,collisions=False)

 def add_dense(self,Q):
  before=len(self.dense)
  for step in range((len(Q)-1)*8+1):
   i=min(step//8,len(Q)-2);u=step/8-i
   self.dense_pose(Q,i,u);mj.mj_collision(self.m,self.d)
   for c in self.d.contact:
    if c.dist < -1e-6:
     ga,gb=int(c.geom1),int(c.geom2)
     if 'robot' in [self.model.kinds[ga],self.model.kinds[gb]]:
      self.pairs.add((ga,gb));self.dense.add((i,float(u),ga,gb))
  return len(self.dense)-before

 def global_value(self,v,prototype,jacobian=False):
  Q=prototype.copy();Q[:,self.indices]=v.reshape(-1,self.k)
  frame=[self.value(row[self.indices],i,jacobian) for i,row in enumerate(Q)]
  dense=sorted(self.dense);gaps=[];gradients=[]
  for i,u,ga,gb in dense:
   self.dense_pose(Q,i,u);points=np.zeros(6);gap=mj.mj_geomDistance(self.m,self.d,ga,gb,.04,points)
   margin=self.margin(ga,gb);gaps.append(200*min(0.,gap-margin));grad=np.zeros(self.k)
   if gap<margin and abs(gap)>1e-9:
    n=(points[3:]-points[:3])/gap
    if n@(self.d.geom_xpos[gb]-self.d.geom_xpos[ga])<0:n=-n
    Pa,_=self.spatial(int(self.m.geom_bodyid[ga]),points[:3]);Pb,_=self.spatial(int(self.m.geom_bodyid[gb]),points[3:]);grad=200*n@(Pb-Pa)
   gradients.append(grad)
  if not jacobian:
   rows=[np.concatenate(frame),np.asarray(gaps)]
   seed=self.parent[:,self.indices].ravel()
   for T,order in self.temporal:rows.append(T@(v-seed if order<3 else v))
   for D,limit,weight in zip(self.derivatives,[self.velocity_limit,self.acceleration_limit],getattr(self,'rate_weights',[.05,.0005])):
    dv=D@v;limits=np.tile(limit,len(dv)//self.k)
    rows.append(weight*np.sign(dv)*np.maximum(abs(dv)-limits,0.))
   return np.concatenate(rows)
  J=block_diag(frame,format='csr');count=len(dense)
  if count:
   gradients=np.array(gradients);fr=np.array([x[0] for x in dense]);u=np.array([x[1] for x in dense])
   rr=np.repeat(np.arange(count),self.k);cc=(fr[:,None]*self.k+np.arange(self.k)).ravel()
   values=(gradients*(1-u[:,None])).ravel();rr=np.r_[rr,rr];cc=np.r_[cc,cc+self.k];values=np.r_[values,(gradients*u[:,None]).ravel()]
   collision=coo_matrix((values,(rr,cc)),shape=(count,len(v))).tocsr()
  else:collision=coo_matrix((0,len(v))).tocsr()
  rate_rows=[]
  for D,limit,weight in zip(self.derivatives,[self.velocity_limit,self.acceleration_limit],getattr(self,'rate_weights',[.05,.0005])):
   dv=D@v;limits=np.tile(limit,len(dv)//self.k)
   rate_rows.append(diags(weight*(abs(dv)>limits))@D)
  return vstack([J,collision,*[T for T,_ in self.temporal],*rate_rows],format='csr')

 def global_refine(self,Q,history):
  for outer in range(4):
   added=self.add_dense(Q)
   print('GLOBAL_CONTACT_SET',outer,'ROWS',len(self.dense),'NEW',added,flush=True)
   # Still refine continuity when a seed has no geometric penetrations.
   start=np.clip(Q[:,self.indices],self.low+1e-12,self.high-1e-12).ravel()
   fit=least_squares(lambda v:self.global_value(v,Q),start,jac=lambda v:self.global_value(v,Q,True),
      bounds=(self.low.ravel(),self.high.ravel()),method='trf',tr_solver='lsmr',x_scale='jac',
      tr_options={'regularize':True,'maxiter':400},max_nfev=60,ftol=1e-10,xtol=1e-10,gtol=1e-9)
   Q[:,self.indices]=fit.x.reshape(-1,self.k)
   history.append(dict(global_round=outer,dense_constraints=len(self.dense),evaluations=fit.nfev,cost=float(fit.cost),status=str(fit.message)))
   print('GLOBAL_CONTACT_SOLVE',outer,'EVALUATIONS',fit.nfev,'COST',fit.cost,flush=True)
  return Q

 def solve(self):
  Q=self.seed.copy();history=[]
  self.add_collisions(Q)
  for outer in range(4):
   for i in range(len(Q)):
    v=Q[i,self.indices]
    fit=least_squares(lambda v:self.value(v,i),np.clip(v,self.low[i]+1e-10,self.high[i]-1e-10),
       jac=lambda v:self.value(v,i,True),bounds=(self.low[i],self.high[i]),max_nfev=90,gtol=1e-10,ftol=1e-10,xtol=1e-10)
    Q[i,self.indices]=fit.x
   new=self.add_collisions(Q);history.append(dict(round=outer,pairs=len(self.pairs),new_pairs=new))
   print('COUPLED_ROUND',outer,'PAIRS',len(self.pairs),'NEW',new,flush=True)
   if not new:break
  # Co-optimize temporal increments over the full clip with a banded window
  # metric. Contact and task rows retain their geometric interpretation.
  D,J=temporal_cost(len(Q));metric=D+J;weight=np.r_[np.full(3,2e-8),np.full(self.k-3,2e-10)]
  for iteration in range(8):
   blocks=[];rhs=[]
   for i,row in enumerate(Q):
    v=row[self.indices];r=self.value(v,i);A=self.value(v,i,True)
    blocks.append(A.T@A+np.eye(self.k)*1e-8);rhs.append(-A.T@r)
   rhs=np.array(rhs)-metric@Q[:,self.indices]*weight
   step=increment(np.array(blocks),rhs,metric,weight,np.maximum(self.low-Q[:,self.indices],-.035),np.minimum(self.high-Q[:,self.indices],.035))
   before=.5*sum(float(self.value(row[self.indices],i)@self.value(row[self.indices],i)) for i,row in enumerate(Q))+.5*float(np.sum(Q[:,self.indices]*(metric@Q[:,self.indices])*weight))
   factor=0.
   for scale in [1.,.5,.25,.125]:
    trial=Q[:,self.indices]+scale*step
    after=.5*sum(float(self.value(trial[i],i)@self.value(trial[i],i)) for i in range(len(Q)))+.5*float(np.sum(trial*(metric@trial)*weight))
    if after<=before+1e-12:factor=scale;break
   Q[:,self.indices]+=factor*step;history.append(dict(window_iteration=iteration,factor=factor,maximum_step=float(abs(step).max())))
   if not factor or abs(step).max()<1e-6:break
  Q=self.global_refine(Q,history)
  return Q,history


def main(problem_type=Problem):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--references',type=Path,required=True)
 p.add_argument('--seed-worker',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--interpolation-only',action='store_true',help='Refine an already fitted candidate using shared subframe constraints')
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';states=a.output/'states';refs.mkdir();states.mkdir()
 seed_report=json.loads((a.seed_worker/'report.json').read_text());assert seed_report['complete']
 name=seed_report.get('focus_clip',seed_report['clips'][0]['clip']);manifest=json.loads((a.references/'manifest.json').read_text());clip=next(c for c in manifest['clips'] if c['clip']==name)
 original=RegisteredModel(a.references,clip);clock,parent,objects,names=original.load()
 source=a.seed_worker/'states'/(name+'_candidate.npz')
 with np.load(source) as z:
  np.testing.assert_array_equal(clock,z['time']);np.testing.assert_array_equal(objects,z['object_pose_wxyz']);seed=z['qpos'].copy()
 calibration=seed_report.get('calibration',clip.get('kinematic_calibration'))
 assert calibration and digest(calibration['path'])==calibration['sha256'],'Native kinematic calibration must remain bound to the recorded seed'
 meta=dict(clip,kinematic_calibration=calibration)
 if seed_report.get('unresolved_immutable_contacts'):
  meta['constraint_hierarchy_failure']=dict(source_report=str((a.seed_worker/'report.json').resolve()),source_report_sha256=digest(a.seed_worker/'report.json'),contacts=seed_report['unresolved_immutable_contacts'])
 failed_reach=seed_report.get('coherent_root_placement',{}).get('arm_only_evidence',{})
 if not seed_report.get('coherent_root_placement',{}).get('accepted',False) and failed_reach.get('arm_only_maximum_sampled_wrist_error_m',0.)>.015:
  meta['arm_reach_failure_evidence']=dict(source_report=str((a.seed_worker/'report.json').resolve()),source_report_sha256=digest(a.seed_worker/'report.json'),**failed_reach)
 model=RegisteredModel(a.references,meta)
 targets=wrists(original,parent,objects,names)
 report=dict(complete=False,accepted=False,executable=False,started=time.time(),clips=[],calibration=calibration,
   parent_manifest_sha256=digest(a.references/'manifest.json'),revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
   method='Coupled bounded body/pelvis/finger IK with fixed foot frames, source wrist and finger targets, native-model calibration, subframe clearance and whole-trajectory continuity/rate penalties. No dynamic feasibility claim.',
   initialization=dict(path=str(source),sha256=digest(source),status='Unpromoted optimizer seed, not an accepted reference'))
 def save():(a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
 save();problem=problem_type(model,parent,seed,objects,names,targets)
 problem.output_dir=a.output
 if hasattr(problem,'description'):report['method']=problem.description
 if a.interpolation_only:
  for feature in seed_report.get('dense_constraint_features',[]):problem.dense.add(tuple(feature));problem.pairs.add(tuple(feature[2:]))
  # Retain previously identified unsafe interpolation regions when refining
  # an older receipt that predates explicit feature serialization.
  previous=seed_report.get('initialization',{})
  if not problem.dense and previous.get('path'):
   path=Path(previous['path']);assert digest(path)==previous['sha256']
   with np.load(path) as z:
    np.testing.assert_array_equal(clock,z['time']);problem.add_dense(z['qpos'])
  history=[];result=problem.global_refine(seed.copy(),history)
 else:result,history=problem.solve()
 if hasattr(problem,'restore_locked_grasp'):result=problem.restore_locked_grasp(result)
 if hasattr(problem,'edit_first_frame'):
  np.testing.assert_array_equal(result[:problem.edit_first_frame],seed[:problem.edit_first_frame])
  np.testing.assert_array_equal(result[problem.edit_last_frame+1:],seed[problem.edit_last_frame+1:])
 report['interpolation_only']=a.interpolation_only
 report['optimization_variables_per_frame']=problem.k
 report['optimization_joint_names']=[names[j-7] for j in problem.indices if j>=7]
 if hasattr(problem,'immutable_contacts'):report['unresolved_immutable_contacts']=problem.immutable_contacts
 if getattr(problem,'tracking_clearance',None):
  bad,depth=problem.bad_intervals(result)
  report['native_tracking_clearance_prediction']=dict(scenario=problem.tracking_clearance.spec,bad_intervals=len(bad),maximum_depth_m=depth,requires_new_native_replay=True)
 if hasattr(problem,'hierarchy_evidence'):report['hierarchy_evidence']=problem.hierarchy_evidence
 if hasattr(problem,'placement_attempt'):report['coherent_root_placement']=problem.placement_attempt
 if hasattr(problem,'contact_evidence'):report['native_contact_evidence']=problem.contact_evidence
 if hasattr(problem,'body_support_revision'):report['body_support_revision']=problem.body_support_revision
 if hasattr(problem,'interpolated_grasp_tracking'):report['interpolated_grasp_tracking']=problem.interpolated_grasp_tracking
 report['dense_constraint_features']=[list(v) for v in sorted(problem.dense)]
 report['clearance_targets_m']=dict(all_enabled_pairs=.00015)
 report['rate_penalties']=getattr(problem,'rate_metadata',dict(body_velocity_rad_s=7.5,finger_velocity_rad_s=2.8,body_acceleration_rad_s2=240.,finger_acceleration_rad_s2=85.,hard_constraints=False))
 metrics={};cases=[]
 comparison_parent=seed if getattr(problem,'compare_seed',False) else parent
 parent_model=model if getattr(problem,'compare_seed',False) else original
 report['comparison_parent']='initialization candidate' if getattr(problem,'compare_seed',False) else 'immutable original'
 for label,Q,which in [('parent',comparison_parent,parent_model),('candidate',result,model)]:
  metrics[label]=audit(which,clock,Q,objects,names,True);file=states/(name+'_'+label+'.npz')
  np.savez(file,time=clock,qpos=Q,object_pose_wxyz=objects,joint_names=np.array(names))
  entry=dict(clip=name,label=label,motion=int(name[-2:]),data=file.name,data_sha256=digest(file),frames=len(clock),duration_s=float(clock[-1]),termination=['reference_end'])
  if label=='candidate' or getattr(problem,'compare_seed',False):entry['kinematic_calibration']=calibration
  cases.append(entry)
 with np.load(a.references/clip['reference']) as z:data={k:z[k].copy() for k in z.files}
 data.update(root_pose_wxyz=result[:,:7],body_joint_positions=result[:,7:36])
 if getattr(problem,'keep_motor_commands',False):
  np.testing.assert_array_equal(result[:,36:],seed[:,36:])
  report['finger_motor_reference_preserved']=True
 else:data['finger_joint_positions']=result[:,36:]
 if 'finger_physical_joint_positions' in data:data['finger_physical_joint_positions']=result[:,36:].copy()
 file=refs/clip['reference'];np.savez(file,**data)
 cumulative_root=np.array(clip.get('root_initial_displacement_world_m',[0.,0.,0.]))+result[0,:3]-parent[0,:3]
 placement_history=list(clip.get('root_placement_history',[]))
 for inherited in seed_report.get('root_placement_history',[]):
  if inherited not in placement_history:placement_history.append(inherited)
 previous_placement=seed_report.get('coherent_root_placement',{})
 for placement in [previous_placement,getattr(problem,'placement_attempt',{})]:
  if placement.get('accepted') and placement not in placement_history:placement_history.append(placement)
 amended=dict(meta,reference_sha256=digest(file),kinematic_calibration=calibration,repair_parent_sha256=clip['reference_sha256'],root_initial_displacement_world_m=cumulative_root.tolist(),root_placement_history=placement_history,local_repair_dofs=report['optimization_joint_names'])
 if not getattr(problem,'keep_motor_commands',False) and amended.get('finger_motor_reference'):
  amended.setdefault('superseded_finger_motor_references',[]).append(dict(reason='Physical fitting output; new motor-reference export and native replay required',evidence=amended.pop('finger_motor_reference')))
 if 'native_tracking_clearance' in amended and amended['native_tracking_clearance']['source_reference_sha256']!=amended['reference_sha256']:
  amended.setdefault('superseded_tracking_scenarios',[]).append(dict(reason='Used as a local prediction while fitting this revision; changed references require a fresh native replay before attributing a new error scenario',evidence=amended.pop('native_tracking_clearance')))
 report['root_placement_history']=placement_history
 newmanifest=copy.deepcopy(manifest);newmanifest.update(clips=[amended],parent_manifest_sha256=report['parent_manifest_sha256'],status='coupled_support_candidate_pending_review',training_started=False)
 (refs/'manifest.json').write_text(json.dumps(newmanifest,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,success_assessed=False),indent=2))
 after=wrists(model,result,objects,names);first,last=clip['contact_interval']
 report['clips']=[dict(clip=name,history=history,metrics=metrics,
   maximum_grasp_interval_wrist_deviation_m={s:float(max(np.linalg.norm(after[s][i][0]-targets[s][i][0]) for i in range(first,last+1))) for s in clip['active_hands']},
   maximum_world_wrist_deviation_m={s:float(max(np.linalg.norm(p-q) for (p,_),(q,_) in zip(targets[s],after[s]))) for s in targets},
   root_translation_world_m=(result[0,:3]-parent[0,:3]).tolist(),maximum_root_translation_deviation_m=float(np.linalg.norm(result[:,:3]-parent[:,:3],axis=1).max()))]
 report.update(complete=True,finished=time.time());save();print('COUPLED_COMPLETE',name,metrics['candidate']['collision_240hz']['maximum_depth_m'],flush=True)

if __name__=='__main__':main()
