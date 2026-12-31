"""Bake tested preload/closure controls into fourteen motor references.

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
    controls=np.array(profile['parameters']);assert controls.shape==(8,) and abs(controls[:6]).max()<=.25 and (controls[6:]==0.).all()
    assert profile.get('velocity_lead_s',0.)==0. and profile.get('finger_reference_advance_frames',0)==0 and profile.get('playback_rate',1.)==1.
    native=None;bias=np.zeros(14)
    if raw.get('diagnostic_preload_evidence'):
        evidence,=[v for v in raw['diagnostic_preload_evidence'] if v['clip']==a.clip];native=Path(evidence['file']);assert digest(native)==evidence['sha256'];bias=np.array(evidence['command_minus_physical_rad'])
    with np.load(f) as z:data={k:z[k].copy() for k in z.files}
    t=data['time'];base=data['finger_joint_positions'];original_base=base.copy();bank=case.get('finger_reference_variant')
    if bank:
        assert raw.get('unmaterialized_finger_reference_variants')
        registrations=raw.get('unmaterialized_finger_reference_variants_by_iteration')
        registered=registrations[case['search_iteration']] if registrations is not None else raw['unmaterialized_finger_reference_variants']
        assert registered[case['env_id']]==bank
        file=Path(bank['path']);assert digest(file)==bank['sha256']
        with np.load(file) as z:
            np.testing.assert_array_equal(z['time'],t);np.testing.assert_array_equal(z['finger_joint_names'],data['finger_joint_names']);base=z['finger_joint_positions'].copy()
        assert base.shape==original_base.shape and np.isfinite(base).all()
    start=c['contact_interval'][0]/30+profile['time_offset_s'];duration=profile['ramp_duration_s'];scale=profile.get('diagnostic_preload_scale',0.)
    basis=np.zeros((6,14))
    for i,group in enumerate([(1,2),(3,4),(5,6),(8,9),(10,11),(12,13)]):basis[i,list(group)]=(1. if i%3==0 else -1.)*(1. if i<3 else -1.)
    limits=raw['finger_target_limits_rad'];np.testing.assert_array_equal(limits['names'],data['finger_joint_names']);lower=np.array(limits['lower']);upper=np.array(limits['upper'])
    def reference(clock,with_closure=False):
        clock=np.minimum(clock,t[-1]);result=np.stack([np.interp(clock,t,base[:,j]) for j in range(14)],-1)
        blend=smooth((clock-(start-duration))/duration) if profile['ramp'] else np.ones_like(clock)
        release=c.get('contact_release_evidence',{}).get('finger_opening_interval_frames')
        lo,hi=np.array(release)/30 if release else (float(t[-1])+1e6,float(t[-1])+1e6+1.)
        blend*=1-smooth((clock-lo)/(hi-lo))
        result+=scale*blend[:,None]*bias
        if with_closure:
            closure_start=c['contact_interval'][0]/30+profile.get('closure_time_offset_s',profile['time_offset_s']);closure_duration=profile.get('closure_ramp_duration_s',duration)
            closure_blend=smooth((clock-(closure_start-closure_duration))/closure_duration) if profile['ramp'] else np.ones_like(clock)
            closure_blend*=1-smooth((clock-lo)/(hi-lo))
            result+=np.clip(closure_blend[:,None]*controls[None,:6],-.24975,.24975)@basis
        return result
    with np.load(trace) as z:
        reconstructed=reference(z['time']);error=float(abs(reconstructed-z['finger_controller_reference']).max()) if 'finger_controller_reference' in z else None
        if error is not None:assert error<3e-5,('Native reference reconstruction mismatch',error)
        requested=reference(z['time'],True);target_error=float(abs(np.clip(requested,lower,upper)-z['finger_target']).max());assert target_error<3e-5,('Native target reconstruction mismatch',target_error)
        materialized=reference(t,True);sampled=np.stack([np.interp(z['time'],t,materialized[:,j]) for j in range(14)],-1);interpolation_error=float(abs(sampled-requested).max())
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';outrefs.mkdir();new=copy.deepcopy(manifest)
    record=dict(method=__doc__,source_probe_report_sha256=digest(rp),source_case_data_sha256=digest(trace),source_reference_sha256=digest(f),source_static_grip_sha256=digest(native) if native else None,source_finger_reference_bank=bank,profile=profile,six_axis_closure_controls_baked=controls[:6].tolist(),maximum_native_reference_reconstruction_error_rad=error,maximum_native_target_reconstruction_error_rad=target_error,materialized_interpolation_difference_rad=interpolation_error,physical_finger_body_object_clock_and_scene_unchanged=True,diagnostic_shortcut_removed=True,requires_fresh_native_replay=True)
    for v in new['clips']:
        target=outrefs/v['reference']
        if v['clip']!=a.clip:target.symlink_to((refs/v['reference']).resolve());continue
        data.setdefault('finger_physical_joint_positions',original_base.copy())
        data['finger_joint_positions']=materialized;np.savez(target,**data);v.update(reference_sha256=digest(target),materialized_contact_preload=record)
        v.setdefault('finger_motor_reference',dict(method='Motor references materialized from an attributed native closure proposal',physical_audit_channel='finger_physical_joint_positions',controller_channel='finger_joint_positions'))['materialized_contact_preload']=record
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());b['pickup_probe']=dict(profiles=[dict(label='materialized_contact_preload_repeat'+str(i),parameters=[0.]*8,ramp=False,playback_rate=1.) for i in range(8)])
    if 'diagnostic_preload_timing_probe' in b:b['previous_diagnostic_preload_timing_probe']=b.pop('diagnostic_preload_timing_probe')
    (a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,materialized_contact_preload=record),indent=2));print('PROBE_MOTOR_REFERENCE_MATERIALIZED',a.clip,error,interpolation_error,flush=True)


if __name__=='__main__':main()
