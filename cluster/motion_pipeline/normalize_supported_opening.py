"""Remove a reversed acquisition's closed settling dwell from supported release.

Keep body, scene, object, clock, acquisition and transport exact. Open physical
digits along a bounded smooth trajectory to the existing aperture; remove the
loaded drive offset promptly and retain the existing native damping law.
This is reference synthesis only. Fresh geometry, visual and native evidence
remain mandatory; an observed acquisition is not a valid loaded time reversal.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np


def smooth(u):
    u=np.clip(u,0.,1.);return u**3*(10+u*(-15+6*u))


def integral(u):return u**6-3*u**5+2.5*u**4


def opening_channels(clock,physical,motor,active,opening,departure,gain,rate_limit=2.6):
    desired=physical.copy();commands=motor.copy()
    available=clock[departure]-clock[opening];delta=physical[departure,active]-physical[opening,active]
    assert available>0 and abs(delta).max()/available<rate_limit
    # Finish opening at the native-safe rate, then hold the verified aperture
    # through the rest of withdrawal. Spreading opening across a long annotated
    # window can leave the hand hooked while the wrist already moves away.
    duration=min(available,float(np.ceil((abs(delta).max()/rate_limit+.15)*30)/30))
    ramp=min(.15,duration/4,max(1/300,duration-abs(delta).max()/rate_limit))
    x=np.clip(clock[opening:departure+1]-clock[opening],0.,duration)
    area=np.empty(len(x));speed=np.empty(len(x));a=x<ramp;b=(x>=ramp)&(x<=duration-ramp);c=x>duration-ramp
    u=x[a]/ramp;area[a]=ramp*integral(u);speed[a]=smooth(u)
    area[b]=ramp/2+x[b]-ramp;speed[b]=1.
    u=(x[c]-(duration-ramp))/ramp;area[c]=duration-1.5*ramp+ramp*(u-integral(u));speed[c]=1-smooth(u)
    progress=area/(duration-ramp);velocity=speed[:,None]*delta/(duration-ramp)
    assert abs(velocity).max()<=rate_limit+1e-8
    values=physical[opening,active]+progress[:,None]*delta
    fully_open=x>=duration;values[fully_open]=physical[departure,active];velocity[fully_open]=0.
    first_bias=motor[opening,active]-physical[opening,active];last_bias=motor[departure,active]-physical[departure,active]
    bias=last_bias+(1-smooth(x/.15))[:,None]*(first_bias-last_bias)
    drive=values+gain[active]*velocity+bias
    drive[fully_open]=motor[departure,active]
    desired[np.ix_(np.arange(opening,departure+1),active)]=values
    commands[np.ix_(np.arange(opening,departure+1),active)]=drive
    for i in [opening,departure]:desired[i]=physical[i];commands[i]=motor[i]
    compensation=np.zeros_like(motor)
    compensation[np.ix_(np.arange(opening,departure+1),active)]=gain[active]*velocity
    return desired,commands,compensation,dict(duration_s=float(duration),annotated_window_s=float(available),opening_complete_frame=int(opening+round(duration*30)),velocity_ramp_s=float(ramp),maximum_physical_opening_speed_rad_s=float(abs(velocity).max()),loaded_offset_removal_s=.15,open_aperture_held_until_departure=True)


def main():
    from .reference_diagnostics import RegisteredModel,digest
    from .stance_lock import audit
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['candidate','probe','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);a=p.parse_args()
    b=json.loads((a.candidate/'bundle.json').read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());c=next(v for v in manifest['clips'] if v['clip']==a.clip)
    raw=json.loads((a.probe/'report.json').read_text());assert raw['complete']
    source_assets=Path(raw['assets_path']);assert digest(source_assets)==raw['assets_sha256'];source_bundle=json.loads(source_assets.read_text())
    sr=Path(source_bundle['reference_dir']);assert digest(sr/'manifest.json')==raw['reference_manifest_sha256']
    sc=next(v for v in json.loads((sr/'manifest.json').read_text())['clips'] if v['clip']==a.clip)
    assert sc['kinematic_calibration']==c['kinematic_calibration'] and sc['mass_kg']==c['mass_kg']
    assert digest(refs/c['reference'])==c['reference_sha256']
    with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
    np.testing.assert_array_equal(data['finger_joint_names'],raw['finger_target_limits_rad']['names'])
    g=raw['finger_gains'];kp=np.array(g['joint_stiffness']);kd=np.array(g['joint_damping'])
    for value in [kp,kd]:np.testing.assert_allclose(value,np.tile(value[0],(len(value),1)))
    assert (kp>0).all();gain=kd[0]/kp[0]
    release=c['contact_release_evidence'];assert release['observed_supported_release'] and release['source_video_review']
    opening,departure=release['finger_opening_interval_frames']
    active=np.array([j for j,n in enumerate(data['finger_joint_names']) if any(str(n).startswith(s+'_') for s in c['active_hands'])])
    physical=data['finger_physical_joint_positions'];motor=data['finger_joint_positions']
    desired,commands,compensation,timing=opening_channels(data['time'],physical,motor,active,opening,departure,gain)
    np.testing.assert_array_equal(desired[:opening+1],physical[:opening+1]);np.testing.assert_array_equal(commands[:opening+1],motor[:opening+1])
    np.testing.assert_array_equal(desired[departure:],physical[departure:]);np.testing.assert_array_equal(commands[departure:],motor[departure:])
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir()
    model=RegisteredModel(refs,c);t,Q,O,names=model.load();newq=Q.copy();newq[:,36:]=desired
    metrics={};cases=[]
    for label,values in [('parent',Q),('candidate',newq)]:
        path=states/(a.clip+'_'+label+'.npz');np.savez(path,time=t,qpos=values,object_pose_wxyz=O,joint_names=np.array(names))
        metrics[label]=audit(model,t,values,O,names,True)
        cases.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=path.name,data_sha256=digest(path),kinematic_calibration=c['kinematic_calibration'],termination=['Supported finger-opening proposal; physical qualification pending']))
    evidence=dict(method=__doc__,source_reference_sha256=c['reference_sha256'],source_gain_report_sha256=digest(a.probe/'report.json'),source_gain_report=str((a.probe/'report.json').resolve()),timing=timing,active_finger_names=data['finger_joint_names'][active].tolist(),body_scene_object_clock_and_loaded_prefix_unchanged=True,native_gains_and_limits_unchanged=True,fresh_native_required=True)
    new=copy.deepcopy(manifest)
    for v in new['clips']:
        path=outrefs/v['reference']
        if v['clip']!=a.clip:path.symlink_to((refs/v['reference']).resolve());continue
        feedforward=data.get('finger_velocity_feedforward_rad',np.zeros_like(commands)).copy()
        take=np.ix_(np.arange(opening,departure+1),active);feedforward[take]=compensation[take]
        data.update(finger_physical_joint_positions=desired,finger_joint_positions=commands,finger_velocity_feedforward_rad=feedforward)
        if 'finger_loaded_motor_offset_fraction' in data:
            fade=1-smooth((data['time'][opening:departure+1]-data['time'][opening])/.15)
            field=data['finger_loaded_motor_offset_fraction']
            field[opening:departure+1]=fade.reshape((-1,)+(1,)*(field.ndim-1))
        np.savez(path,**data)
        v['previous_finger_motor_reference_before_supported_opening']=v.get('finger_motor_reference')
        v.update(reference_sha256=digest(path),supported_opening_normalization=evidence,finger_motor_reference=dict(method=__doc__,physical_audit_channel='finger_physical_joint_positions',controller_channel='finger_joint_positions',velocity_feedforward=dict(kd_over_kp_seconds=gain.tolist()),supported_opening=evidence))
        for key in ['native_tracking_clearance','grasp_motion_targets','grasp_posture_lock','materialized_contact_preload']:
            if key in v:v.setdefault('superseded_opening_specs',[]).append(dict(field=key,evidence=v.pop(key)))
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());b.pop('full_pickup_validation',None)
    for row in cases:
        paired=refs if row['label']=='parent' else outrefs
        row.update(reference_dir=str(paired.resolve()),reference_manifest_sha256=digest(paired/'manifest.json'))
    b['pickup_probe']=dict(profiles=[dict(label='supported_opening_zero_repeat'+str(i),parameters=[0.]*8,ramp=False,playback_rate=1.) for i in range(32)])
    (a.output/'bundle.json').write_text(json.dumps(b,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence,clips=[dict(clip=a.clip,metrics=metrics)]),indent=2))
    print('SUPPORTED_OPENING_NORMALIZED',a.clip,timing,flush=True)


if __name__=='__main__':main()
