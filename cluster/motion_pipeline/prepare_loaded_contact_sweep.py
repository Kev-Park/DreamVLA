"""Redistribute bounded digit closure only after a measured unsupported lift.

Keep the exact original body, motor reference, object and scene. Separate load
stage closure from acquisition preload timing using the unchanged six-axis hand
action law. Proposals are deterministic diagnostic hypotheses, not task approval.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['candidate','probe','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True)
p.add_argument('--controls',type=Path,help='JSON array of one to thirty-two six-axis proposals; exact values, no sampling');a=p.parse_args()
b=json.loads((a.candidate/'bundle.json').read_text());refs=Path(b['reference_dir']);m=json.loads((refs/'manifest.json').read_text());c=next(v for v in m['clips'] if v['clip']==a.clip)
raw=json.loads((a.probe/'report.json').read_text());assert raw['complete'];case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data];file=a.probe/case['data'];assert digest(file)==case['data_sha256']
assert c['reference_sha256']==case['reference_sha256'] or c['materialized_contact_preload']['source_reference_sha256']==case['reference_sha256']
with np.load(file) as z:
    h=z['object_pose_wxyz'][:,2]-np.median(z['object_pose_wxyz'][:15,2]);take=np.flatnonzero((h>.08)&(np.linalg.norm(z['object_pose_wxyz'][:,:3]-z['reference_object'][:,:3],axis=1)<.05));assert len(take);begin=float(z['time'][take[0]])+.1
patterns=[[0,0,0],[.08,0,0],[0,.08,0],[0,.16,0],[.08,.08,0],[.16,.16,0],[.08,.16,-.04],[.16,.16,-.08],[.04,-.08,0],[.08,-.16,0],[.16,-.08,-.04],[0,.08,-.08],[0,.16,-.08],[0,0,-.04],[0,0,-.08],[.08,0,-.04]]
rng=np.random.default_rng(301230);profiles=[];bank=json.loads(a.controls.read_text()) if a.controls else None
if bank is not None:assert 1<=len(bank)<=32 and np.array(bank).shape==(len(bank),6) and abs(np.array(bank)).max()<=.24
for i in range(len(bank) if bank is not None else 32):
    values=np.array(bank[i],dtype=float) if bank is not None else np.tile(patterns[i%16],2).astype(float)
    if bank is None and i>=16:values+=rng.normal(0.,.025,6)
    if c['active_hands']!=['left','right']:raise ValueError('This load-sharing bank requires two hands')
    values=np.r_[np.clip(values,-.24,.24),0.,0.].tolist()
    q=dict(label='loaded_contact_'+str(i),per_clip={v['clip']:(values if v['clip']==a.clip else [0.]*8) for v in m['clips']},ramp=True,time_offset_s=0.,ramp_duration_s=.3,closure_time_offset_s=begin+.35-c['contact_interval'][0]/30,closure_ramp_duration_s=.35,diagnostic_preload_scale=0.,playback_rate=1.)
    profiles.append(q)
b['pickup_probe']=dict(profiles=profiles,production_action_law_changed=False)
evidence=dict(method=__doc__,clip=a.clip,source_candidate_sha256=digest(a.candidate/'bundle.json'),source_native_sha256=digest(file),correction_begin_s=begin,seed=301230,control_bank_sha256=digest(a.controls) if a.controls else None,profiles=profiles,all_references_and_physics_unchanged=True,training_gate_passed=False)
a.output.mkdir(parents=True,exist_ok=False);(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,evidence=evidence),indent=2));print('LOADED_CONTACT_SWEEP',a.clip,begin,flush=True)
