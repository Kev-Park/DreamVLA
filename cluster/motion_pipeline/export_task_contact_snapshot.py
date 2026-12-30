"""Export an immutable bounded contact-window snapshot for early native testing.

The optimizer may continue. Its receipt and state must agree at the instant of
export. Preserve motor targets and the independent scene/object clock exactly.
Snapshot completion never means optimizer, physical or visual qualification.
"""
import argparse,copy,hashlib,io,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import audit

p=argparse.ArgumentParser(description=__doc__)
for k in ['candidate','worker','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--profile',type=int,required=True)
p.add_argument('--scope',choices=['post_acquisition','disengagement'],default='post_acquisition');a=p.parse_args()
receipt_bytes=(a.worker/'window_checkpoint.json').read_bytes();receipt=json.loads(receipt_bytes)
state_bytes=(a.worker/'window_checkpoint.npz').read_bytes();assert hashlib.sha256(state_bytes).hexdigest()==receipt['state_sha256']
with np.load(io.BytesIO(state_bytes)) as z:t=z['time'];Q=z['qpos'];O=z['object_pose_wxyz'];names=z['joint_names'].tolist()
b=json.loads((a.candidate/'bundle.json').read_text());source=Path(b['reference_dir']);manifest=json.loads((source/'manifest.json').read_text());clip=receipt['reference_metadata']['clip'];c=next(v for v in manifest['clips'] if v['clip']==clip)
with np.load(source/c['reference']) as z:data={k:z[k].copy() for k in z.files}
parent=np.c_[data['root_pose_wxyz'],data['body_joint_positions'],data['finger_physical_joint_positions']]
np.testing.assert_array_equal(t,data['time']);np.testing.assert_array_equal(O,data['object_pose_wxyz']);np.testing.assert_array_equal(Q[:,:7],parent[:,:7]);np.testing.assert_array_equal(Q[:,7:19],parent[:,7:19]);np.testing.assert_allclose(Q[:,36:],parent[:,36:],atol=1e-8)
assert abs(Q[:,7:36]-parent[:,7:36]).max()<=.180001
scenario=receipt['reference_metadata']['native_tracking_clearance'];trace=Path(scenario['source_data']);assert digest(trace)==scenario['source_data_sha256']
with np.load(trace) as z:
    actual=z['object_pose_wxyz'];lift=np.flatnonzero((actual[:,2]-np.median(actual[:15,2])>.08)&(np.linalg.norm(actual[:,:3]-z['reference_object'][:,:3],axis=1)<.05))
    assert len(lift),'No measured loaded acquisition to preserve'
    locked_until=float(z['time'][lift[0]])+.15
duration=.35
if a.scope=='disengagement':locked_until=c['contact_release_evidence']['finger_opening_interval_frames'][0]/30;duration=.15
u=np.clip((t-locked_until)/duration,0.,1.);blend=u*u*u*(10+u*(-15+6*u))
Q[:,7:36]=parent[:,7:36]+blend[:,None]*(Q[:,7:36]-parent[:,7:36])
Q[:,36:]=parent[:,36:]
np.testing.assert_array_equal(Q[t<=locked_until],parent[t<=locked_until])
profile=copy.deepcopy(b['pickup_probe']['profiles'][a.profile]);b['pickup_probe']['profiles']=[copy.deepcopy(profile) for _ in range(8)]
for i,v in enumerate(b['pickup_probe']['profiles']):v['label']='contact_window_repeat'+str(i)
a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';states=a.output/'states';refs.mkdir();states.mkdir();new=copy.deepcopy(manifest)
evidence=dict(method=__doc__,source_bundle_sha256=digest(a.candidate/'bundle.json'),source_checkpoint=receipt,optimizer_complete=False,correction_scope=a.scope,acquisition_prefix_locked_until_s=locked_until,correction_onset_blend_s=duration,source_native_acquisition_sha256=digest(trace),fresh_native_required=True)
for v in new['clips']:
    dst=refs/v['reference']
    if v['clip']!=clip:dst.symlink_to((source/v['reference']).resolve());continue
    data['body_joint_positions']=Q[:,7:36];np.savez(dst,**data);v.update(reference_sha256=digest(dst),measured_contact_window_snapshot=evidence)
metrics={};cases=[];model=RegisteredModel(source,c)
for label,V in [('parent',parent),('candidate',Q)]:
    file=states/(clip+'_'+label+'.npz');np.savez(file,time=t,qpos=V,object_pose_wxyz=O,joint_names=np.array(names));metrics[label]=audit(model,t,V,O,names,True);cases.append(dict(clip=clip,label=label,motion=int(clip[-2:]),data=file.name,data_sha256=digest(file),kinematic_calibration=c['kinematic_calibration'],termination=['Unfinished contact-window snapshot; physical validation pending']))
(refs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(refs.resolve());(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence,clips=[dict(clip=clip,metrics=metrics)]),indent=2));print('TASK_CONTACT_SNAPSHOT',clip,receipt['round'],receipt['window_center'],flush=True)
