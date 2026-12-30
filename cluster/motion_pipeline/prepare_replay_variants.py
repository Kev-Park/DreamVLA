"""Prepare attributed, data-defined timing variants of one exact native trial.

Retain its references, assets and hand controls. Override only bounded diagnostic
clock/lead settings for the selected clip. Results require materialization and
fresh zero-residual replay; they cannot directly qualify a training reference.
"""
import argparse,copy,json
from pathlib import Path
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['probe','bank','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True);a=p.parse_args()
raw=json.loads((a.probe/'report.json').read_text());assert raw['complete']
case,=[c for c in raw['cases'] if c['clip']==a.clip and c['data']==a.case_data]
assert digest(a.probe/case['data'])==case['data_sha256']
assets=Path(raw['assets_path']);assert digest(assets)==raw['assets_sha256']
bundle=json.loads(assets.read_text());manifest=json.loads((Path(bundle['reference_dir'])/'manifest.json').read_text())
assert digest(Path(bundle['reference_dir'])/'manifest.json')==raw['reference_manifest_sha256']
bank=json.loads(a.bank.read_text());assert 1<=len(bank)<=32
profiles=[]
for variant in bank:
    q=copy.deepcopy(case['profile']);q.update(variant['overrides']);q['label']=variant['label']
    assert set(variant['overrides'])<=set(['playback_rate','finger_reference_advance_frames','velocity_lead_s'])
    assert .25<=q.get('playback_rate',1.)<=1.
    assert q.get('finger_reference_advance_frames',0) in range(5)
    assert 0<=q.get('velocity_lead_s',0.)<=.15
    assert not (q.get('finger_reference_advance_frames',0) and q.get('velocity_lead_s',0.))
    profile=copy.deepcopy(case['profile']);profile.update(label=q['label'],parameters=[0.]*8)
    profile['per_clip']={c['clip']:(case['profile']['parameters'] if c['clip']==a.clip else [0.]*8) for c in manifest['clips']}
    profile['per_clip_timing']={a.clip:q};profiles.append(profile)
bundle['pickup_probe']=dict(bundle['pickup_probe'],profiles=profiles,search_rounds=1)
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,clip=a.clip,source_report_sha256=digest(a.probe/'report.json'),source_data_sha256=case['data_sha256'],bank_sha256=digest(a.bank),profiles=profiles),indent=2))
print('EXACT_REPLAY_VARIANTS',a.clip,len(profiles),flush=True)
