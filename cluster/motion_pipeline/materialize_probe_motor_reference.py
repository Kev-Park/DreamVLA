"""Bake a tested preload hypothesis into fourteen attributed motor references.

Physical finger targets, body, object, scene and clock remain fixed. Reconstruct
the exact diagnostic command analytically, check it against its native trace,
remove the diagnostic shortcut, and require a fresh complete native replay.
This changes reference data only, never the hand action law or physics.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest


def smooth(x):
    x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['probe','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True);a=p.parse_args()
    rp=a.probe/'report.json';raw=json.loads(rp.read_text());assert raw['complete']
    case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data];trace=a.probe/case['data'];assert digest(trace)==case['data_sha256']
    assets=Path(raw['assets_path']);assert digest(assets)==raw['assets_sha256'];b=json.loads(assets.read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());assert digest(refs/'manifest.json')==raw['reference_manifest_sha256']
    c=next(c for c in manifest['clips'] if c['clip']==a.clip);f=refs/c['reference'];assert digest(f)==case['reference_sha256']==c['reference_sha256'];profile=case['profile']
    assert profile['parameters']==[0.]*8 and profile.get('velocity_lead_s',0.)==0. and profile.get('finger_reference_advance_frames',0)==0 and profile.get('playback_rate',1.)==1.
    evidence,=[v for v in raw['diagnostic_preload_evidence'] if v['clip']==a.clip];native=Path(evidence['file']);assert digest(native)==evidence['sha256'];bias=np.array(evidence['command_minus_physical_rad'])
    with np.load(f) as z:data={k:z[k].copy() for k in z.files}
    t=data['time'];base=data['finger_joint_positions'];start=c['contact_interval'][0]/30+profile['time_offset_s'];duration=profile['ramp_duration_s'];scale=profile['diagnostic_preload_scale']
    def reference(clock):
        clock=np.minimum(clock,t[-1]);result=np.stack([np.interp(clock,t,base[:,j]) for j in range(14)],-1)
        blend=smooth((clock-(start-duration))/duration) if profile['ramp'] else np.ones_like(clock)
        lo,hi=np.array(c['contact_release_evidence']['finger_opening_interval_frames'])/30;blend*=1-smooth((clock-lo)/(hi-lo))
        return result+scale*blend[:,None]*bias
    with np.load(trace) as z:
        reconstructed=reference(z['time']);error=float(abs(reconstructed-z['finger_controller_reference']).max());assert error<3e-5,('Native reference reconstruction mismatch',error)
        materialized=reference(t);sampled=np.stack([np.interp(z['time'],t,materialized[:,j]) for j in range(14)],-1);interpolation_error=float(abs(sampled-reconstructed).max())
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';outrefs.mkdir();new=copy.deepcopy(manifest)
    record=dict(method=__doc__,source_probe_report_sha256=digest(rp),source_case_data_sha256=digest(trace),source_reference_sha256=digest(f),source_static_grip_sha256=digest(native),profile=profile,maximum_native_reference_reconstruction_error_rad=error,materialized_interpolation_difference_rad=interpolation_error,physical_finger_body_object_clock_and_scene_unchanged=True,diagnostic_shortcut_removed=True,requires_fresh_native_replay=True)
    for v in new['clips']:
        target=outrefs/v['reference']
        if v['clip']!=a.clip:target.symlink_to((refs/v['reference']).resolve());continue
        data['finger_joint_positions']=materialized;np.savez(target,**data);v.update(reference_sha256=digest(target),materialized_contact_preload=record)
        v['finger_motor_reference']['materialized_contact_preload']=record
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());b['pickup_probe']=dict(profiles=[dict(label='materialized_contact_preload_repeat'+str(i),parameters=[0.]*8,ramp=False,playback_rate=1.) for i in range(8)])
    if 'diagnostic_preload_timing_probe' in b:b['previous_diagnostic_preload_timing_probe']=b.pop('diagnostic_preload_timing_probe')
    (a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,materialized_contact_preload=record),indent=2));print('PROBE_MOTOR_REFERENCE_MATERIALIZED',a.clip,error,interpolation_error,flush=True)


if __name__=='__main__':main()
