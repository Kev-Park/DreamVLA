"""Materialize paired kinematic seeds after an independently calibrated reference.

This does no fitting and never asserts pickup. It prevents silently mixing an
old object track with a newly calibrated robot/object reference pair.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import audit

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--body-workers',type=Path,nargs='+');a=p.parse_args()
refs=a.candidate/'references';manifest=json.loads((refs/'manifest.json').read_text());source=json.loads((a.candidate/'report.json').read_text());assert source['complete']
a.output.mkdir(parents=True,exist_ok=False)
rebased=copy.deepcopy(manifest);paired=dict(complete=True,cases=[],policy_evaluated=False);combined=dict(complete=False,accepted=False,executable=False,method=__doc__,clips=[])
if a.body_workers:
 (a.output/'references').mkdir();(a.output/'states').mkdir()
for c in manifest['clips']:
 folder=a.output/c['clip'];states=folder/'states';states.mkdir(parents=True)
 model=RegisteredModel(refs,c);clock,Q,O,names=model.load();parent_Q=Q.copy();body_source=None;body_report={};inherited=list(c.get('root_placement_history',[]));body_meta=c
 for root in a.body_workers or []:
  worker=root/c['clip'];rp=worker/'report.json'
  if not rp.exists():continue
  body_report=json.loads(rp.read_text())
  if not body_report['complete']:continue
  file=worker/'states'/(c['clip']+'_candidate.npz')
  with np.load(file) as z:
   np.testing.assert_array_equal(clock,z['time']);np.testing.assert_array_equal(np.array(names),z['joint_names']);Q=z['qpos'].copy()
   same_object_track=np.array_equal(O,z['object_pose_wxyz'])
  body_source=dict(path=str(file.resolve()),sha256=digest(file),source_report_sha256=digest(rp),object_track_rebased_explicitly=True,new_manifest_sha256=digest(refs/'manifest.json'))
  inherited=body_report.get('root_placement_history',[])
  if (worker/'references/manifest.json').exists():body_meta=next(v for v in json.loads((worker/'references/manifest.json').read_text())['clips'] if v['clip']==c['clip'])
  else:body_meta=body_report.get('reference_metadata',c)
  break
 path=states/(c['clip']+'_candidate.npz');np.savez(path,time=clock,qpos=Q,object_pose_wxyz=O,joint_names=np.array(names))
 row=next((v for v in source['clips'] if v['clip']==c['clip']),None)
 parent_metrics=row['metrics']['candidate'] if row else audit(model,clock,parent_Q,O,names,True)
 metrics=audit(model,clock,Q,O,names,True) if body_source else parent_metrics
 report=dict(complete=True,accepted=False,executable=False,method=__doc__,calibration=c['kinematic_calibration'],
     source_manifest_sha256=digest(refs/'manifest.json'),source_report_sha256=digest(a.candidate/'report.json'),
     clips=[dict(clip=c['clip'],metrics=dict(candidate=metrics))],state_sha256=digest(path),reference_metadata=body_meta,
     body_source=body_source,root_placement_history=inherited,coherent_root_placement=body_report.get('coherent_root_placement',{}))
 (folder/'report.json').write_text(json.dumps(report,indent=2))
 if not a.body_workers:
  # A seed has the same immutable data as its source. Expose the ordinary
  # single-clip worker reference contract so the shared restoration tools can
  # consume it without copying poses or guessing their source directory.
  worker_refs=folder/'references';worker_refs.mkdir()
  (worker_refs/c['reference']).symlink_to((refs/c['reference']).resolve())
  worker_manifest=copy.deepcopy(manifest);worker_manifest['clips']=[copy.deepcopy(c)]
  (worker_refs/'manifest.json').write_text(json.dumps(worker_manifest,indent=2))
 if a.body_workers:
  new=next(v for v in rebased['clips'] if v['clip']==c['clip'])
  with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
  data.update(root_pose_wxyz=Q[:,:7],body_joint_positions=Q[:,7:36],finger_joint_positions=Q[:,36:]);target=a.output/'references'/c['reference'];np.savez(target,**data)
  new.update(reference_sha256=digest(target),body_rebase_source=body_source,root_placement_history=body_meta.get('root_placement_history',inherited))
  for key in ['root_initial_displacement_world_m','supported_reach_revision','body_support_revision','local_repair_dofs','planning_joint_adjacency']:
   if key in body_meta:new[key]=body_meta[key]
  if body_source:
   for key in ['grasp_motion_targets','grasp_posture_lock','contact_interval','contact_release_evidence','motion_revision_interval_frames','refinement_scope_revision','native_tracking_clearance','arm_reach_failure_evidence','finger_reference_revision','superseded_tracking_scenario','superseded_tracking_scenarios','constraint_hierarchy_failure']:
    if key in body_meta:
     assert same_object_track,'Cannot reuse contact targets against a different object track; regenerate paired targets'
     new[key]=body_meta[key]
  for label,values in [('parent',parent_Q),('candidate',Q)]:
   file=a.output/'states'/(c['clip']+'_'+label+'.npz');np.savez(file,time=clock,qpos=values,object_pose_wxyz=O,joint_names=np.array(names))
   paired['cases'].append(dict(clip=c['clip'],label=label,motion=int(c['clip'][-2:]),data=file.name,data_sha256=digest(file),frames=len(clock),duration_s=float(clock[-1]),termination=['explicit body/object rebase seed; not pickup'],kinematic_calibration=c['kinematic_calibration']))
  combined['clips'].append(dict(clip=c['clip'],body_source=body_source,metrics=dict(parent=parent_metrics,candidate=metrics)))
if a.body_workers:
 rebased.update(parent_manifest_sha256=digest(refs/'manifest.json'),status='explicit_body_object_rebase_seed_pending_refinement',training_started=False)
 (a.output/'references/manifest.json').write_text(json.dumps(rebased,indent=2));(a.output/'states/report.json').write_text(json.dumps(paired,indent=2));combined['complete']=True;(a.output/'report.json').write_text(json.dumps(combined,indent=2))
 candidates=[p for p in [a.candidate/'bundle.json',a.candidate.parent/'bundle.json'] if p.is_file() and Path(json.loads(p.read_text())['reference_dir']).resolve()==refs.resolve()]
 assert candidates,'No asset bundle is bound to the exact source candidate references'
 assert len({digest(p) for p in candidates})==1,'Ambiguous source asset bundles'
 bundle=json.loads(candidates[0].read_text());bundle['reference_dir']=str((a.output/'references').resolve());bundle['body_rebase_report']=str((a.output/'report.json').resolve());bundle['source_bundle_sha256']=digest(candidates[0]);(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
print('CALIBRATION_ALIGNED_SEEDS',len(manifest['clips']))
