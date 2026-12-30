"""Test load-stage compensation after a materialized acquisition hypothesis.

Preserve the entire base reference, including its previously tested contact
preload. Add bounded static-offset increments near reference lift-off through
the existing diagnostic interface. No geometry, physics or action-law changes.
Incomplete base trials supply hypotheses only; no result inherits acceptance.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['candidate','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True);a=p.parse_args()
b=json.loads((a.candidate/'bundle.json').read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());c=next(c for c in manifest['clips'] if c['clip']==a.clip);assert c.get('materialized_contact_preload')
f=refs/c['reference'];assert digest(f)==c['reference_sha256']
with np.load(f) as z:
    t=z['time'];height=z['object_pose_wxyz'][:,2]-np.median(z['object_pose_wxyz'][:15,2]);lift=float(t[np.flatnonzero(height>.03)[0]])
source=Path(c['finger_motor_reference']['source_static_data']);assert digest(source)==c['finger_motor_reference']['source_static_data_sha256']
raw=json.loads((source.parent/'report.json').read_text());assert raw['complete'] and raw['search_complete'];case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data_sha256']==digest(source)]
a.output.mkdir(parents=True,exist_ok=False);bank=a.output/'preload_hypothesis';bank.mkdir();(bank/case['data']).symlink_to(source.resolve());bank_report=copy.deepcopy(raw);bank_report.update(cases=[case],source_report_sha256=digest(source.parent/'report.json'),diagnostic_hypothesis_only=True);(bank/'report.json').write_text(json.dumps(bank_report,indent=2))
profiles=[]
for label,scale,duration,delay in [('base_only',0.,.3,0.),('load_plus20',.2,.3,0.),('load_plus40',.4,.3,0.),('load_plus60',.6,.3,0.),('load_plus40_gentle',.4,.5,-.1),('load_plus40_later',.4,.3,.2),('load_plus20_later',.2,.3,.2),('load_plus60_gentle',.6,.5,0.)]:
    profiles.append(dict(label=label,per_clip={v['clip']:[0.]*8 for v in manifest['clips']},ramp=True,time_offset_s=lift+delay-c['contact_interval'][0]/30,ramp_duration_s=duration,diagnostic_preload_scale=scale,playback_rate=1.))
b['pickup_probe']=dict(profiles=profiles,diagnostic_preload_hypotheses=str(bank.resolve()),production_action_law_changed=False)
evidence=dict(method=__doc__,source_candidate_report_sha256=digest(a.candidate/'report.json'),base_reference_sha256=digest(f),source_native_grip_sha256=digest(source),reference_lift_threshold_m=.03,reference_lift_time_s=lift,profiles=profiles,base_reference_files_bitwise_unchanged=True,requires_materialization_and_fresh_native_validation=True)
b['loaded_preload_probe']=evidence;(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence),indent=2));print('LOADED_PRELOAD_PROBE',a.clip,lift,flush=True)
