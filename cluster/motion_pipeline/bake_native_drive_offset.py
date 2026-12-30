"""Retain measured implicit-drive command headroom after a physical-pose repair.

Clipped torque estimates do not uniquely recover a saturated drive command.
Preserve the recorded clipped command, add only the fitted physical pose delta
and its existing damping compensation, then require a fresh zero-residual replay.
This changes reference data, not actuator gains, bounds or the hand action law.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['candidate','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True)
    p.add_argument('--retained-headroom',type=float,default=1.,help='Fraction of the recorded command headroom retained beyond the torque-derived target; bounded reconstruction hypothesis, not a gain change')
    a=p.parse_args();assert 0.<=a.retained_headroom<=1.
    bundle=json.loads((a.candidate/'bundle.json').read_text());refs=Path(bundle['reference_dir'])
    manifest=json.loads((refs/'manifest.json').read_text());c=next(c for c in manifest['clips'] if c['clip']==a.clip)
    source=Path(c['measured_task_contact_refinement']['tracking_scenario']['source_data'])
    assert digest(source)==c['measured_task_contact_refinement']['source_case_sha256']
    raw=json.loads((source.parent/'report.json').read_text());assert raw['complete']
    case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==source.name]
    assert case['data_sha256']==digest(source)
    with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
    assert 'finger_inverse_drive_blend' in data and digest(refs/c['reference'])==c['reference_sha256']
    t=data['time']
    with np.load(source) as z:
        physical=np.stack([np.interp(t,z['time'],z['qpos'][:,36+j]) for j in range(14)],-1)
        targets=np.stack([np.interp(t,z['time'],z['finger_target'][:,j]) for j in range(14)],-1)
        np.testing.assert_array_equal(z['joint_names'][29:],data['finger_joint_names'])
    gains=raw['finger_gains'];kp=np.array(gains['joint_stiffness']);kd=np.array(gains['joint_damping'])
    for value in [kp,kd]:np.testing.assert_allclose(value,np.tile(value[0],(len(value),1)))
    delta=data['finger_physical_joint_positions']-physical
    ff=np.gradient(delta,t,axis=0)*(kd[0]/kp[0])
    inverse=data['finger_joint_positions'].copy();offset=targets+delta+ff
    data['finger_joint_positions']=inverse+a.retained_headroom*(offset-inverse)
    data['finger_velocity_feedforward_rad']=(1-a.retained_headroom)*data['finger_velocity_feedforward_rad']+a.retained_headroom*ff
    data['finger_source_native_target']=targets
    data['finger_source_native_physical']=physical
    a.output.mkdir(parents=True,exist_ok=False);newrefs=a.output/'references';newrefs.mkdir()
    out=copy.deepcopy(manifest)
    evidence=dict(method=__doc__,source_native_data_sha256=digest(source),physical_candidate_sha256=c['reference_sha256'],retained_saturated_command_headroom_fraction=a.retained_headroom,maximum_physical_delta_rad=float(abs(delta).max()),maximum_damping_offset_rad=float(abs(ff).max()),body_physical_fingers_object_scene_and_clock_unchanged=True,fresh_zero_residual_required=True)
    for v in out['clips']:
        dst=newrefs/v['reference']
        if v['clip']!=a.clip:dst.symlink_to((refs/v['reference']).resolve());continue
        np.savez(dst,**data);v['reference_sha256']=digest(dst)
        v['previous_finger_motor_reference_before_offset_preservation']=copy.deepcopy(v['finger_motor_reference'])
        v['finger_motor_reference'].update(method=__doc__,native_drive_offset_preservation=evidence)
    (newrefs/'manifest.json').write_text(json.dumps(out,indent=2));bundle['reference_dir']=str(newrefs.resolve())
    bundle['pickup_probe']=dict(profiles=[dict(label='native_headroom_repeat'+str(i),parameters=[0.]*8,ramp=False,playback_rate=1.) for i in range(8)])
    (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    (a.output/'states').symlink_to((a.candidate/'states').resolve(),target_is_directory=True)
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence),indent=2))
    print('NATIVE_DRIVE_OFFSET_CANDIDATE',a.clip,evidence,flush=True)


if __name__=='__main__':main()
