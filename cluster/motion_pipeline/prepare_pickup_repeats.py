"""Repeat an exact zero-control reference and freshly audit its physical channel.

This prepares diagnostic environments only. Neither a nominal geometric screen
nor a repeated label constitutes pickup qualification or robustness evidence.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['assets','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True)
    a=p.parse_args();b=json.loads(a.assets.read_text());refs=Path(b['reference_dir'])
    c=next(c for c in json.loads((refs/'manifest.json').read_text())['clips'] if c['clip']==a.clip)
    profile=b['pickup_probe']['profiles'][0]
    for v in [profile.get('parameters',[0.]*8),*profile.get('per_clip',{}).values()]:np.testing.assert_array_equal(v,np.zeros(8))
    assert not profile.get('finger_reference_variants')
    for timing in [profile,*profile.get('per_clip_timing',{}).values()]:
        assert timing.get('playback_rate',1.)==1. and not any(timing.get(k,0.) for k in ['velocity_lead_s','finger_reference_advance_frames','diagnostic_body_feedback_gain','diagnostic_preload_scale'])
    a.output.mkdir(parents=True,exist_ok=False)
    m=RegisteredModel(refs,c);t,Q,O,names=m.load();metrics=audit(m,t,Q,O,names,True)
    b['pickup_probe']['profiles']=[dict(copy.deepcopy(profile),label='zero_repeat'+str(i)) for i in range(32)]
    b['pickup_probe']['search_rounds']=1
    (a.output/'bundle.json').write_text(json.dumps(b,indent=2))
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,source_assets_sha256=digest(a.assets),source_profile=0,repeats=32,reference_and_physics_unchanged=True,clip=a.clip,reference_sha256=c['reference_sha256'],physical_channel_metrics=metrics),indent=2))
    print('ZERO_REPEATS_READY',a.clip,metrics['collision_240hz']['maximum_depth_m'],flush=True)


if __name__=='__main__':main()
