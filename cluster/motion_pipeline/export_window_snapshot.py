"""Export a checksum-consistent unfinished optimizer checkpoint as a seed.

Complete means the snapshot export is complete, not that optimization or pickup
has passed. Preserve the upstream report/receipt at export and all source data.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import audit

p=argparse.ArgumentParser(description=__doc__)
for k in ['worker','references','output']:p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();receipt_path=a.worker/'window_checkpoint.json';receipt_bytes=receipt_path.read_bytes();receipt=json.loads(receipt_bytes);file=a.worker/'window_checkpoint.npz'
assert receipt['valid_snapshot_export'] and digest(file)==receipt['state_sha256'],'Checkpoint changed during read; retry a consistent snapshot'
with np.load(file) as z:snapshot={k:z[k].copy() for k in z.files}
source_report_bytes=(a.worker/'report.json').read_bytes();source_report=json.loads(source_report_bytes);manifest=json.loads((a.references/'manifest.json').read_text());assert digest(a.references/'manifest.json')==source_report['parent_manifest_sha256']
name=receipt['reference_metadata']['clip'];c=next(c for c in manifest['clips'] if c['clip']==name);model=RegisteredModel(a.references,c);clock,parent,O,names=model.load();Q=snapshot['qpos']
for key,value in [('time',clock),('object_pose_wxyz',O),('joint_names',np.array(names))]:np.testing.assert_array_equal(snapshot[key],value)
assert np.isfinite(Q).all() and Q.shape==parent.shape;np.testing.assert_array_equal(Q[:,3:7],parent[:,3:7])
offset=Q[:,:3]-parent[:,:3];np.testing.assert_allclose(offset,np.tile(offset[0],(len(Q),1)),atol=1e-9);assert abs(offset[:,2]).max()<1e-9
placement=receipt.get('coherent_root_placement') or {};assert abs(offset).max()<1e-9 or placement.get('accepted')
if placement.get('accepted'):np.testing.assert_allclose(offset[0],placement['translation_world_m'],atol=1e-9)
a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';states=a.output/'states';refs.mkdir();states.mkdir();metrics={};cases=[]
for label,values in [('parent',parent),('candidate',Q)]:
 metrics[label]=audit(model,clock,values,O,names,True);target=states/(name+'_'+label+'.npz');np.savez(target,time=clock,qpos=values,object_pose_wxyz=O,joint_names=np.array(names));cases.append(dict(clip=name,label=label,motion=int(name[-2:]),data=target.name,data_sha256=digest(target),kinematic_calibration=c['kinematic_calibration'],termination=['Unfinished optimizer snapshot; unpromoted seed']))
with np.load(a.references/c['reference']) as z:data={k:z[k].copy() for k in z.files}
data.update(root_pose_wxyz=Q[:,:7],body_joint_positions=Q[:,7:36],finger_joint_positions=Q[:,36:])
if 'finger_physical_joint_positions' in data:data['finger_physical_joint_positions']=Q[:,36:].copy()
target=refs/c['reference'];np.savez(target,**data)
new=copy.deepcopy(manifest);meta=copy.deepcopy(receipt['reference_metadata']);meta['reference_sha256']=digest(target);meta['root_initial_displacement_world_m']=(np.array(c.get('root_initial_displacement_world_m',[0.,0.,0.]))+offset[0]).tolist();history=list(c.get('root_placement_history',[]))
if placement.get('accepted') and placement not in history:history.append(placement)
meta['root_placement_history']=history;changed=[n for j,n in enumerate(names) if abs(Q[:,7+j]-parent[:,7+j]).max()>1e-10];meta['local_repair_dofs']=sorted(set(c.get('local_repair_dofs',[]))|set(changed));new.update(clips=[meta],status='Unfinished optimizer snapshot, pending refinement/physical validation',training_started=False)
(refs/'manifest.json').write_text(json.dumps(new,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2));(a.output/'source_optimizer_report_at_export.json').write_bytes(source_report_bytes);(a.output/'source_checkpoint_at_export.json').write_bytes(receipt_bytes)
report=dict(complete=True,snapshot_export_complete=True,upstream_optimizer_complete=source_report['complete'],accepted=False,executable=False,method=__doc__,calibration=c['kinematic_calibration'],comparison_parent='initialization candidate',source_checkpoint_sha256=digest(a.output/'source_checkpoint_at_export.json'),source_snapshot_sha256=receipt['state_sha256'],source_optimizer_revision=source_report['revision'],root_placement_history=history,coherent_root_placement=placement,clips=[dict(clip=name,metrics=metrics)],training_gate_passed=False)
(a.output/'report.json').write_text(json.dumps(report,indent=2));print('UNFINISHED_SNAPSHOT_EXPORTED',name,receipt['round'],receipt['window_center'],flush=True)
