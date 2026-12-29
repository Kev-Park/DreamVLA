"""Coupled reference candidate: fixed feet, source wrists, native FK and clearance.

The parent is always the immutable original reference. A separately attributed
reviewed seed is only an optimizer initialization. No policy or task scoring.
"""
import argparse,copy,json,subprocess,time,sys
from pathlib import Path
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest
from .repair_reference_support import wrists
from .stance_lock import audit,increment,temporal_cost


class Problem:
 def __init__(self,model,parent,seed,objects,names,targets):
  self.model=model;self.m,self.d=model.m,model.d;self.parent=parent;self.seed=seed;self.objects=objects;self.names=names
  self.targets=targets;self.indices=np.r_[0,1,2,np.arange(7,36)];self.joints=np.array([self.m.joint(n).id for n in names[:29]])
  self.dofs=self.m.jnt_dofadr[self.joints];self.pairs=set()
  self.low=np.c_[parent[:,:3]-[.04,.04,.06],np.tile(self.m.jnt_range[self.joints,0],(len(parent),1))]
  self.high=np.c_[parent[:,:3]+[.04,.04,.02],np.tile(self.m.jnt_range[self.joints,1],(len(parent),1))]
  self.anchor={}
  model.pose(seed[0],objects[0],names,collisions=False)
  for s,b in model.ankles.items():self.anchor[b]=(self.d.xpos[b].copy(),self.d.xmat[b].reshape(3,3).copy())
  self.reg=np.r_[.003,.003,.003,[.0015 if 'waist' in n or any(t in n for t in ['hip','knee','ankle']) else .0003 for n in names[:29]]]
  self.reg*=.2

 def pose(self,v,i):
  q=self.seed[i].copy();q[self.indices]=v;self.model.pose(q,self.objects[i],self.names,collisions=False);return q

 def spatial(self,body,point=None):
  P,A=np.zeros((2,3,self.m.nv))
  if point is None:mj.mj_jacBody(self.m,self.d,P,A,body)
  else:mj.mj_jac(self.m,self.d,P,A,point,body)
  root=self.model.R.T if self.model.belongs(body,self.model.root) else np.zeros((3,3))
  return np.c_[root,P[:,self.dofs]],np.c_[np.zeros((3,3)),A[:,self.dofs]]

 def value(self,v,i,jacobian=False):
  self.pose(v,i);rows=[];jac=[]
  for b,(p,B) in self.anchor.items():
   P,A=self.spatial(b);rows.extend([10*(p-self.d.xpos[b]),Rotation.from_matrix(B@self.d.xmat[b].reshape(3,3).T).as_rotvec()])
   jac.extend([-10*P,-A])
  for side in self.targets:
   b=self.m.body(side+'_wrist_yaw_link').id;p,B=self.targets[side][i];P,A=self.spatial(b)
   w=2. if side in self.model.clip['active_hands'] else .2
   rows.extend([w*(p-self.d.xpos[b]),w*.1*Rotation.from_matrix(B@self.d.xmat[b].reshape(3,3).T).as_rotvec()]);jac.extend([-w*P,-w*.1*A])
  rows.append(self.reg*(v-self.seed[i,self.indices]));jac.append(np.diag(self.reg))
  for ga,gb in sorted(self.pairs):
   points=np.zeros(6);gap=mj.mj_geomDistance(self.m,self.d,ga,gb,.04,points)
   rows.append(np.array([8*min(0.,gap-.00012)]))
   grad=np.zeros(32)
   if gap<.00012 and abs(gap)>1e-9:
    n=(points[3:]-points[:3])/gap
    if n@(self.d.geom_xpos[gb]-self.d.geom_xpos[ga])<0:n=-n
    Pa,_=self.spatial(int(self.m.geom_bodyid[ga]),points[:3]);Pb,_=self.spatial(int(self.m.geom_bodyid[gb]),points[3:]);grad=8*n@(Pb-Pa)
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
  D,J=temporal_cost(len(Q));metric=D+J;weight=np.r_[np.full(3,2e-8),np.full(29,2e-10)]
  for iteration in range(8):
   blocks=[];rhs=[]
   for i,row in enumerate(Q):
    v=row[self.indices];r=self.value(v,i);A=self.value(v,i,True)
    blocks.append(A.T@A+np.eye(32)*1e-8);rhs.append(-A.T@r)
   rhs=np.array(rhs)-metric@Q[:,self.indices]*weight
   step=increment(np.array(blocks),rhs,metric,weight,np.maximum(self.low-Q[:,self.indices],-.035),np.minimum(self.high-Q[:,self.indices],.035))
   before=sum(float(self.value(row[self.indices],i)@self.value(row[self.indices],i)) for i,row in enumerate(Q))
   factor=0.
   for scale in [1.,.5,.25,.125]:
    after=sum(float(self.value(row[self.indices]+scale*step[i],i)@self.value(row[self.indices]+scale*step[i],i)) for i,row in enumerate(Q))
    if after<=before+1e-12:factor=scale;break
   Q[:,self.indices]+=factor*step;history.append(dict(window_iteration=iteration,factor=factor,maximum_step=float(abs(step).max())))
   if not factor or abs(step).max()<1e-6:break
  return Q,history


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--references',type=Path,required=True)
 p.add_argument('--seed-worker',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';states=a.output/'states';refs.mkdir();states.mkdir()
 seed_report=json.loads((a.seed_worker/'report.json').read_text());assert seed_report['complete']
 name=seed_report['clips'][0]['clip'];manifest=json.loads((a.references/'manifest.json').read_text());clip=next(c for c in manifest['clips'] if c['clip']==name)
 original=RegisteredModel(a.references,clip);clock,parent,objects,names=original.load()
 source=a.seed_worker/'states'/(name+'_candidate.npz')
 with np.load(source) as z:
  np.testing.assert_array_equal(clock,z['time']);np.testing.assert_array_equal(objects,z['object_pose_wxyz']);seed=z['qpos'].copy()
 calibration=seed_report['calibration'];meta=dict(clip,kinematic_calibration=calibration);model=RegisteredModel(a.references,meta)
 targets=wrists(original,parent,objects,names)
 report=dict(complete=False,accepted=False,executable=False,started=time.time(),clips=[],calibration=calibration,
   parent_manifest_sha256=digest(a.references/'manifest.json'),revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
   method='Coupled 32-variable bounded body/pelvis IK with fixed foot frames, source wrist targets, native-model calibration, active collision features and banded temporal refinement.',
   initialization=dict(path=str(source),sha256=digest(source),status='Unpromoted optimizer seed, not an accepted reference'))
 def save():(a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
 save();problem=Problem(model,parent,seed,objects,names,targets);result,history=problem.solve();metrics={};cases=[]
 for label,Q,which in [('parent',parent,original),('candidate',result,model)]:
  metrics[label]=audit(which,clock,Q,objects,names,True);file=states/(name+'_'+label+'.npz')
  np.savez(file,time=clock,qpos=Q,object_pose_wxyz=objects,joint_names=np.array(names))
  entry=dict(clip=name,label=label,motion=int(name[-2:]),data=file.name,data_sha256=digest(file),frames=len(clock),duration_s=float(clock[-1]),termination=['reference_end'])
  if label=='candidate':entry['kinematic_calibration']=calibration
  cases.append(entry)
 with np.load(a.references/clip['reference']) as z:data={k:z[k].copy() for k in z.files}
 data.update(root_pose_wxyz=result[:,:7],body_joint_positions=result[:,7:36],finger_joint_positions=result[:,36:]);file=refs/clip['reference'];np.savez(file,**data)
 amended=dict(clip,reference_sha256=digest(file),kinematic_calibration=calibration,repair_parent_sha256=clip['reference_sha256'],root_initial_displacement_world_m=(result[0,:3]-parent[0,:3]).tolist())
 newmanifest=copy.deepcopy(manifest);newmanifest.update(clips=[amended],parent_manifest_sha256=report['parent_manifest_sha256'],status='coupled_support_candidate_pending_review',training_started=False)
 (refs/'manifest.json').write_text(json.dumps(newmanifest,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,success_assessed=False),indent=2))
 after=wrists(model,result,objects,names);first,last=clip['contact_interval']
 report['clips']=[dict(clip=name,history=history,metrics=metrics,
   maximum_grasp_interval_wrist_deviation_m={s:float(max(np.linalg.norm(after[s][i][0]-targets[s][i][0]) for i in range(first,last+1))) for s in clip['active_hands']},
   maximum_world_wrist_deviation_m={s:float(max(np.linalg.norm(p-q) for (p,_),(q,_) in zip(targets[s],after[s]))) for s in targets},
   root_translation_world_m=(result[0,:3]-parent[0,:3]).tolist(),maximum_root_translation_deviation_m=float(np.linalg.norm(result[:,:3]-parent[:,:3],axis=1).max()))]
 report.update(complete=True,finished=time.time());save();print('COUPLED_COMPLETE',name,metrics['candidate']['collision_240hz']['maximum_depth_m'],flush=True)

if __name__=='__main__':main()
