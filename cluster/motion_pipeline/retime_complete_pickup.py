"""Slow a complete existing pickup path, including supported acquisition.

Unlike post-acquisition transport retiming, this tests closing impacts as well.
Resample the same body, physical fingers, independent object path and video
clock. Adjust motor targets for changed damping at the new desired speed while
retaining their nominal load torque. No controller or physics change. Native
replay and paired dense/visual evidence are required; no acceptance is inherited.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np


def preserve_nominal_drive_load(arrays,old,source,rate,gain):
    """Preserve kp*(motor-physical)-kd*velocity along the retimed path.

Use the actual physical channel's derivative. A historical cached feedforward
array can predate later pose edits and is not an independent torque estimate.
Native implicit dynamics, saturation and contact still require validation.
"""
    velocity=np.gradient(old['finger_physical_joint_positions'],old['time'],axis=0)
    ff=np.column_stack([np.interp(source,old['time'],velocity[:,j]*gain[j]) for j in range(14)])
    motor=arrays['finger_joint_positions']+(rate-1)*ff
    return motor,rate*ff


def main():
    from .reference_diagnostics import RegisteredModel,digest
    from .retime_after_acquisition import resample
    from .stance_lock import audit
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['assets','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--rate',type=float,default=.5);a=p.parse_args()
    assert .25<=a.rate<1
    b=json.loads(a.assets.read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text())
    c=next(v for v in manifest['clips'] if v['clip']==a.clip);source_file=refs/c['reference'];assert digest(source_file)==c['reference_sha256']
    assert not b.get('pickup_body_prescription_diagnostic')
    for v in b['pickup_probe']['profiles']:
        for values in [v.get('parameters',[0.]*8),*v.get('per_clip',{}).values()]:assert values==[0.]*8
        assert not v.get('finger_reference_variants')
    with np.load(source_file) as z:old=dict(z)
    clock=np.arange(int(np.ceil(old['time'][-1]/a.rate*30))+1)/30
    source=np.minimum(clock*a.rate,old['time'][-1]);arrays=resample(old,clock,source,0.)
    np.testing.assert_array_equal(arrays['body_joint_positions'][::int(1/a.rate)][:len(old['time'])],old['body_joint_positions']) if a.rate==.5 else None
    gain=np.asarray(c['finger_motor_reference']['velocity_feedforward']['kd_over_kp_seconds']);assert gain.shape==(14,) and (gain>0).all()
    arrays['finger_joint_positions'],arrays['finger_velocity_feedforward_rad']=preserve_nominal_drive_load(arrays,old,source,a.rate,gain)
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir();new=copy.deepcopy(manifest)
    evidence=dict(method=__doc__,source_assets_sha256=digest(a.assets),source_reference_sha256=digest(source_file),rate=a.rate,old_duration_s=float(old['time'][-1]),duration_s=float(clock[-1]),nominal_implicit_drive_load_torque_preserved=True,damping_compensation_recomputed_from_physical_channel=True,source_video_clock_explicit=True,physics_controller_and_spatial_paths_unchanged=True,qualification_inherited=False,
        source_motor_maximum_speed_rad_s=float(abs(np.gradient(old['finger_joint_positions'],old['time'],axis=0)).max()),candidate_motor_maximum_speed_rad_s=float(abs(np.gradient(arrays['finger_joint_positions'],clock,axis=0)).max()))
    frame=lambda i:int(round(i/a.rate))
    for v in new['clips']:
        dst=outrefs/v['reference']
        if v['clip']!=a.clip:dst.symlink_to((refs/v['reference']).resolve());continue
        np.savez(dst,**arrays);v.update(reference_sha256=digest(dst),frames=len(clock),last_timestamp_s=float(clock[-1]),contact_interval=[frame(i) for i in v['contact_interval']],complete_path_retiming=evidence)
        release=v.get('contact_release_evidence',{})
        if 'finger_opening_interval_frames' in release:release['finger_opening_interval_frames']=[frame(i) for i in release['finger_opening_interval_frames']]
        for key in ['neutral_return_frame','revision_start_frame']:
            if key in release:release[key]=frame(release[key])
        for key in ['grasp_motion_targets','grasp_posture_lock','native_tracking_clearance','full_pickup_validation','retained_native_grasp']:
            if key in v:v.setdefault('superseded_timing_bound_specs',[]).append(dict(field=key,evidence=v.pop(key)))
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());b.pop('full_pickup_validation',None)
    b['pickup_probe']=dict(profiles=[dict(label='complete_retimed_zero_repeat'+str(i),parameters=[0.]*8,ramp=False,playback_rate=1.) for i in range(32)],search_rounds=1)
    (a.output/'bundle.json').write_text(json.dumps(b,indent=2));cases=[];metrics={}
    for label,folder in [('parent',refs),('candidate',outrefs)]:
        spec=next(v for v in json.loads((folder/'manifest.json').read_text())['clips'] if v['clip']==a.clip)
        model=RegisteredModel(folder,spec);t,Q,O,names=model.load();f=states/(a.clip+'_'+label+'.npz');np.savez(f,time=t,qpos=Q,object_pose_wxyz=O,joint_names=np.array(names))
        metrics[label]=audit(model,t,Q,O,names,True)
        cases.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=f.name,data_sha256=digest(f),reference_dir=str(folder.resolve()),reference_manifest_sha256=digest(folder/'manifest.json'),kinematic_calibration=spec['kinematic_calibration'],termination=['Complete-path retiming; unqualified kinematic proposal']))
    (states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence,clips=[dict(clip=a.clip,metrics=metrics)]),indent=2));print('COMPLETE_PICKUP_RETIMED',a.clip,evidence,flush=True)


if __name__=='__main__':main()
