"""Compare attributed contact-preload timings through the existing probe.

Keep body, independent object, physical-finger plan and source clock fixed.
Separate the measured fourteen-joint contact offset from physical tracking plus
damping feedforward, then test eight bounded ramp/scale hypotheses in parallel.
These are diagnostic references, not a controller change or approved motion.
A selected result must be baked into reference data and retested before training.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['assets','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True);a=p.parse_args()
b=json.loads(a.assets.read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());c=next(c for c in manifest['clips'] if c['clip']==a.clip)
motor=c['finger_motor_reference'];source=Path(motor['source_static_data']);assert digest(source)==motor['source_static_data_sha256']
raw=json.loads((source.parent/'report.json').read_text());assert raw['complete'] and raw['search_complete']
case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data_sha256']==digest(source)]
assert case['retained_fraction']>=.95 and case['hand_geometry_screen_passed']
a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';bank=a.output/'preload_hypothesis';outrefs.mkdir();bank.mkdir()
(bank/case['data']).symlink_to(source.resolve());bank_report=copy.deepcopy(raw);bank_report.update(cases=[case],source_report_sha256=digest(source.parent/'report.json'),diagnostic_hypothesis_only=True)
(bank/'report.json').write_text(json.dumps(bank_report,indent=2));new=copy.deepcopy(manifest)
for v in new['clips']:
    target=outrefs/v['reference'];f=refs/v['reference']
    if v['clip']!=a.clip:target.symlink_to(f.resolve());continue
    assert digest(f)==v['reference_sha256']
    with np.load(f) as z:data={k:z[k].copy() for k in z.files}
    data['finger_joint_positions']=data['finger_physical_joint_positions']+data['finger_velocity_feedforward_rad']
    data['finger_loaded_motor_offset_fraction']=np.zeros(len(data['time']))
    np.savez(target,**data);v.update(reference_sha256=digest(target),diagnostic_preload_timing_probe=dict(method=__doc__,source_reference_sha256=digest(f),source_native_grip_sha256=digest(source)))
profiles=[]
for label,scale,offset in [('no_preload',0.,0.),('early_static',1.,-.4),('contact_static',1.,-.2),('settled_static',1.,0.),('late_static',1.,.2),('contact_60percent',.6,-.2),('contact_80percent',.8,-.2),('contact_120percent',1.2,-.2)]:
    profiles.append(dict(label=label,per_clip={v['clip']:[0.]*8 for v in new['clips']},ramp=True,time_offset_s=offset,ramp_duration_s=.3,diagnostic_preload_scale=scale,playback_rate=1.))
(outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());b['pickup_probe']=dict(profiles=profiles,diagnostic_preload_hypotheses=str(bank.resolve()),production_action_law_changed=False)
evidence=dict(method=__doc__,source_assets_sha256=digest(a.assets),source_native_grip_sha256=digest(source),hypothesis_report_sha256=digest(bank/'report.json'),clip=a.clip,profiles=profiles,requires_materialization_and_fresh_native_replay=True,training_gate_passed=False)
b['diagnostic_preload_timing_probe']=evidence;(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence),indent=2));print('PRELOAD_TIMING_PROBE',a.clip,flush=True)
