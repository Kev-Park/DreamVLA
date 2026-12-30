"""Resolve documented downward reach deficits through a supported crouch seed.

Infer a small smooth vertical root correction from failed wrist IK, then solve
leg IK against the original planted foot frames. Keep object/scene references
and timing fixed. The output is an unpromoted seed requiring arm/contact refit,
collision audits and the full pickup test, not an executable motion claim.
"""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import osqp
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import solve,audit

p=argparse.ArgumentParser(description=__doc__)
for k in ['assets','worker','output']:p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';states=a.output/'states';refs.mkdir();states.mkdir()
assets=json.loads(a.assets.read_text());source=Path(assets['reference_dir']);manifest=json.loads((source/'manifest.json').read_text());out=copy.deepcopy(manifest)
failed=json.loads((a.worker/'report.json').read_text());assert failed['complete'];name=failed['clips'][0]['clip'];target=next(c for c in out['clips'] if c['clip']==name)
model=RegisteredModel(source,target);clock,Q,objects,names=model.load()
with np.load(a.worker/'states'/(name+'_candidate.npz')) as z:
 np.testing.assert_array_equal(clock,z['time']);np.testing.assert_array_equal(objects,z['object_pose_wxyz']);np.testing.assert_allclose(Q,z['qpos'],atol=1e-12)
spec=target['grasp_motion_targets'];assert digest(spec['path'])==spec['sha256'];plan=np.load(spec['path']);errors=[]
for i in range(len(Q)):
 model.pose(Q[i],objects[i],names,collisions=False);row=[]
 for side in target['active_hands']:
  b=model.m.body(side+'_wrist_yaw_link').id;actual=model.R@model.d.xpos[b]+model.t;row.append(plan[side+'_position_world'][i,2]-actual[2])
 # The lower body must make both active hands reachable. A median can leave
 # the more constrained hand above its floor grasp while the other compensates
 # with ordinary elbow flexion. Keep the existing bounded crouch and audits.
 errors.append(np.min(row))
errors=np.array(errors);metadata=json.loads(Path(spec['metadata']).read_text());first=metadata['wrist_arrival_frame'];last=target.get('contact_release_evidence',{}).get('finger_opening_interval_frames',[len(Q)-1])[0]
assert errors[first:last+1].min()<-.002,'No measured downward grasp-reach deficit justifies a crouch'
# Blurring a required reach correction can smooth away the very depth that
# makes the grasp reachable. Use a minimal smooth profile with pointwise
# acquisition/carry depth constraints, retaining the existing 6cm seed bound.
n=len(Q);required=np.zeros(n);required[first:last+1]=np.clip(-errors[first:last+1]+.001,0.,.06)
I=sp.eye(n,format='csc');D=sp.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n),format='csc');D2=sp.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n),format='csc')
upper=np.full(n,.06);upper[0]=upper[-1]=0.;required[0]=required[-1]=0.
A=sp.vstack([I,-30*D,-900*D2],format='csc');base_velocity=30*D@Q[:,2];base_acceleration=900*D2@Q[:,2]
solver=osqp.OSQP();solver.setup(P=I+8*D.T@D+80*D2.T@D2,q=np.zeros(n),A=A,l=np.r_[required,-.6-base_velocity,-10.-base_acceleration],u=np.r_[upper,.6-base_velocity,10.-base_acceleration],verbose=False,eps_abs=1e-8,eps_rel=1e-8,polishing=True,max_iter=25000)
fit=solver.solve();assert fit.info.status_val in [1,2],fit.info.status;depth=fit.x
assert (depth>=required-2e-7).all() and (depth<=upper+2e-7).all()
profile=-depth
model.pose(Q[0],objects[0],names,collisions=False);anchors={s:(model.d.xpos[b].copy(),model.d.xmat[b].reshape(3,3).copy()) for s,b in model.ankles.items()}
seed=Q.copy();seed[:,2]+=profile;result,history,foot_targets=solve(model,clock,seed,objects,names,anchors_override=anchors)
np.testing.assert_array_equal(result[:,:2],Q[:,:2]);np.testing.assert_array_equal(result[:,3:7],Q[:,3:7])
meta=dict(method=__doc__,source_worker=str(a.worker.resolve()),source_report_sha256=digest(a.worker/'report.json'),maximum_downward_wrist_error_m=float(-errors.min()),maximum_root_lowering_m=float(-profile.min()),reach_constraint_frames=[first,last],profile_solver=fit.info.status,profile_method='Minimum-depth sparse QP with pointwise acquisition/carry reach needs, fixed start/end, total root velocity/acceleration bounds; planted-leg IK follows. Full nonlinear grasp and collision checks remain required.',foot_targets=foot_targets,leg_ik_history=history,training_started=False)
report=dict(complete=False,accepted=False,executable=False,clips=[],support_reach=meta,started=time.time());review=dict(complete=True,cases=[],policy_evaluated=False)
for c in out['clips']:
 m=RegisteredModel(source,c);t,old,O,n=m.load();new=result if c['clip']==name else old;metrics={}
 for label,poses in [('parent',old),('candidate',new)]:
  metrics[label]=audit(m,t,poses,O,n,True);file=states/(c['clip']+'_'+label+'.npz');np.savez(file,time=t,qpos=poses,object_pose_wxyz=O,joint_names=np.array(n))
  review['cases'].append(dict(clip=c['clip'],label=label,motion=int(c['clip'][-2:]),data=file.name,data_sha256=digest(file),frames=len(t),duration_s=float(t[-1]),termination=['supported reach seed; not pickup'],kinematic_calibration=c['kinematic_calibration']))
 if c['clip']==name:
  with np.load(source/c['reference']) as z:data={k:z[k].copy() for k in z.files}
  data.update(root_pose_wxyz=new[:,:7],body_joint_positions=new[:,7:36],finger_joint_positions=new[:,36:]);np.savez(refs/c['reference'],**data)
  c.update(reference_sha256=digest(refs/c['reference']),supported_reach_history=[*c.get('supported_reach_history',[]),*([c['supported_reach_revision']] if c.get('supported_reach_revision') else []),meta],supported_reach_revision=meta)
 else:(refs/c['reference']).symlink_to((source/c['reference']).resolve())
 report['clips'].append(dict(clip=c['clip'],metrics=metrics))
out.update(status='supported_reach_seed_pending_refinement',training_started=False,parent_manifest_sha256=digest(source/'manifest.json'))
(refs/'manifest.json').write_text(json.dumps(out,indent=2));(states/'report.json').write_text(json.dumps(review,indent=2))
bundle=copy.deepcopy(assets);bundle['reference_dir']=str(refs.resolve());bundle['supported_reach_report']=str((a.output/'report.json').resolve());(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
report.update(complete=True,finished=time.time());(a.output/'report.json').write_text(json.dumps(report,indent=2));print('SUPPORTED_REACH_SEED',name,meta,flush=True)
