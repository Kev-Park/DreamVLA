"""Freeze offline feedback-synthesized arm commands as an unqualified reference.

Preserve the independent object, source-video clock, motor targets, root, legs
and waist. Record downsampling error and require a new native replay with no
feedback before accepting physical or visual feasibility. Never freeze the
measured object trajectory as its own target.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import audit

p=argparse.ArgumentParser(description=__doc__)
for k in ['probe','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True);a=p.parse_args()
rp=a.probe/'report.json';raw=json.loads(rp.read_text());assert raw['complete'] and raw.get('diagnostic_body_feedback')
case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data];trace=a.probe/case['data'];assert digest(trace)==case['data_sha256']
assets=Path(raw['assets_path']);assert digest(assets)==raw['assets_sha256'];b=json.loads(assets.read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());assert digest(refs/'manifest.json')==raw['reference_manifest_sha256'];c=next(v for v in manifest['clips'] if v['clip']==a.clip)
source=refs/c['reference'];assert digest(source)==case['reference_sha256'];control=copy.deepcopy(case['profile']);assert control.pop('diagnostic_body_feedback_gain',0)>0 or control.pop('diagnostic_collision_projection_margin_m',0)>0
control.pop('diagnostic_collision_projection_margin_m',None)
assert control.get('diagnostic_preload_scale',0.)==0. and control.get('playback_rate',1.)==1. and control.get('velocity_lead_s',0.)==0. and control.get('finger_reference_advance_frames',0)==0
assert control['parameters'][6:]==[0.,0.]
with np.load(source) as z:data={k:z[k].copy() for k in z.files}
t=data['time'];parent=np.c_[data['root_pose_wxyz'],data['body_joint_positions'],data['finger_physical_joint_positions']]
with np.load(trace) as z:
    rt=z['time'];command=z['body_target'];body=np.stack([np.interp(t,rt,command[:,j]) for j in range(29)],-1)
    sampled=np.stack([np.interp(rt,t,body[:,j]) for j in range(29)],-1);take=rt<=t[-1];error=float(abs(sampled[take]-command[take]).max())
    np.testing.assert_allclose(z['reference_time'],np.minimum(rt,t[-1]),atol=3e-6)
np.testing.assert_allclose(body[:,:15],data['body_joint_positions'][:,:15],atol=3e-6)
body[:,:15]=data['body_joint_positions'][:,:15]
assert abs(body-data['body_joint_positions']).max()<=.1801
Q=parent.copy();Q[:,7:36]=body
a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir();new=copy.deepcopy(manifest)
evidence=dict(method=__doc__,source_probe_report_sha256=digest(rp),source_raw_data_sha256=digest(trace),source_reference_sha256=digest(source),source_body_feedback=raw['diagnostic_body_feedback'],source_profile=case['profile'],maximum_command_downsampling_error_rad=error,maximum_body_change_rad=float(abs(body-data['body_joint_positions']).max()),independent_object_root_legs_waist_finger_commands_and_clock_unchanged=True,feedback_removed=True,requires_fresh_fixed_reference_native_replay=True)
for v in new['clips']:
    dst=outrefs/v['reference']
    if v['clip']!=a.clip:dst.symlink_to((refs/v['reference']).resolve());continue
    data['body_joint_positions']=body;np.savez(dst,**data);v.update(reference_sha256=digest(dst),offline_body_synthesis=evidence)
model=RegisteredModel(refs,c);metrics={};cases=[]
for label,V in [('parent',parent),('candidate',Q)]:
    f=states/(a.clip+'_'+label+'.npz');np.savez(f,time=t,qpos=V,object_pose_wxyz=data['object_pose_wxyz'],joint_names=np.r_[data['body_joint_names'],data['finger_joint_names']]);names=np.r_[data['body_joint_names'],data['finger_joint_names']].tolist();metrics[label]=audit(model,t,V,data['object_pose_wxyz'],names,True);cases.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=f.name,data_sha256=digest(f),kinematic_calibration=c['kinematic_calibration'],termination=['Frozen offline arm synthesis; fixed-reference native replay required']))
(outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve())
values=control.pop('parameters');control['per_clip']={v['clip']:(values if v['clip']==a.clip else [0.]*8) for v in new['clips']}
b['pickup_probe']=dict(profiles=[dict(copy.deepcopy(control),label='frozen_body_repeat'+str(i)) for i in range(8)],production_action_law_changed=False)
(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence,clips=[dict(clip=a.clip,metrics=metrics)]),indent=2));print('BODY_SYNTHESIS_FROZEN',a.clip,evidence,flush=True)
