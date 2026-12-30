"""Repair leg-only support collisions with fixed feet and a bounded root envelope.

Preserve arm/waist/finger joints and the independent object track. The output is
a supported seed, not a pickup: arm contact refitting and native validation must
follow any root displacement. This is not a balance certificate.
"""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import solve,audit

p=argparse.ArgumentParser(description=__doc__)
for k in ['references','worker','output']:p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';states=a.output/'states';refs.mkdir();states.mkdir()
manifest=json.loads((a.references/'manifest.json').read_text());assert len(manifest['clips'])==1
c=manifest['clips'][0];model=RegisteredModel(a.references,c);clock,Q,O,names=model.load();worker=json.loads((a.worker/'report.json').read_text());assert worker['complete']
with np.load(a.worker/'states'/(c['clip']+'_candidate.npz')) as z:np.testing.assert_array_equal(Q,z['qpos']);np.testing.assert_array_equal(O,z['object_pose_wxyz'])
pairs=set();evidence=[]
def leg(b):return any(k in b for k in ['hip_','knee_','ankle_'])
def support_body(b):return leg(b) or 'pelvis' in b
for i in range(len(Q)):
 model.pose(Q[i],O[i],names)
 for hit in model.collisions():
  if hit['category']=='robot_robot' and all(support_body(b) for b in hit['bodies']):
   pairs.add(tuple(model.m.geom(n).id for n in hit['geoms']));evidence.append(dict(frame=i,**hit))
audit_result=worker['clips'][0]['metrics']['candidate']['collision_240hz']
foot_only=bool(audit_result['worst']) and audit_result['maximum_depth_m']<.002 and all(h['category']=='robot_room' and any('ankle_' in b for b in h['bodies']) and h['world_position'][2]<.01 for h in audit_result['worst'])
assert pairs or foot_only,'No attributed leg-only or submillimeter ground-support collision to repair'
model.pose(Q[0],O[0],names,collisions=False);anchors={s:(model.d.xpos[b].copy(),model.d.xmat[b].reshape(3,3).copy()) for s,b in model.ankles.items()}
support_margin=0.
if foot_only and not pairs:
 # Fixed-foot nonlinear IK can acquire a tiny between-frame floor overlap.
 # Add a measured, bounded contact clearance instead of moving the root or
 # silently excluding support colliders. This is a submillimeter stance
 # adjustment, not a free-body support/balance certificate.
 support_margin=audit_result['maximum_depth_m']+.0003
 anchors={s:(p+model.R.T@np.array([0.,0.,support_margin]),B) for s,(p,B) in anchors.items()}
 result,history,targets=solve(model,clock,Q,O,names,anchors_override=anchors)
 np.testing.assert_array_equal(result[:,:3],Q[:,:3]);evidence=audit_result['worst']
else:result,history,targets=solve(model,clock,Q,O,names,anchors_override=anchors,root_height_bounds=(Q[:,2]-.002,Q[:,2]+.008),clearance_pairs=sorted(pairs))
keep=[7+j for j,n in enumerate(names) if not leg(n)];np.testing.assert_array_equal(result[:,keep],Q[:,keep]);np.testing.assert_array_equal(result[:,3:7],Q[:,3:7])
metrics={};cases=[]
for label,q in [('parent',Q),('candidate',result)]:
 metrics[label]=audit(model,clock,q,O,names,True);file=states/(c['clip']+'_'+label+'.npz');np.savez(file,time=clock,qpos=q,object_pose_wxyz=O,joint_names=np.array(names));cases.append(dict(clip=c['clip'],label=label,motion=int(c['clip'][-2:]),data=file.name,data_sha256=digest(file),kinematic_calibration=c['kinematic_calibration'],termination=['Supported seed; no physical pickup claim']))
meta=dict(method=__doc__,source_report=str(a.worker/'report.json'),source_report_sha256=digest(a.worker/'report.json'),blocking_contacts=evidence,root_envelope_relative_m=dict(xy=.02,z=[-.002,.008]),root_displacement_range_m=np.array([(result[:,:3]-Q[:,:3]).min(0),(result[:,:3]-Q[:,:3]).max(0)]).tolist(),foot_targets=targets,history=history,previous_support_revision=c.get('supported_reach_revision'))
meta['ground_contact_clearance_adjustment_world_m']=support_margin
with np.load(a.references/c['reference']) as z:data={k:z[k].copy() for k in z.files}
data.update(root_pose_wxyz=result[:,:7],body_joint_positions=result[:,7:36],finger_joint_positions=result[:,36:]);file=refs/c['reference'];np.savez(file,**data)
new=copy.deepcopy(manifest);new['clips'][0].update(reference_sha256=digest(file),supported_reach_revision=meta);new.update(status='supported_leg_clearance_seed_pending_arm_refit',training_started=False)
(refs/'manifest.json').write_text(json.dumps(new,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
report=dict(complete=True,accepted=False,executable=False,method=__doc__,calibration=c['kinematic_calibration'],source_manifest_sha256=digest(a.references/'manifest.json'),root_placement_history=worker.get('root_placement_history',[]),supported_reach_revision=meta,clips=[dict(clip=c['clip'],metrics=metrics)],finished=time.time())
(a.output/'report.json').write_text(json.dumps(report,indent=2));print('SUPPORT_COLLISION_SEED',c['clip'],meta['root_displacement_range_m'],metrics['candidate']['collision_240hz']['maximum_depth_m'],flush=True)
