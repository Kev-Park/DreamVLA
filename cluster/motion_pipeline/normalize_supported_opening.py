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


def closure_channels(clock,physical,motor,active,begin,finish,gain,source_feedforward=None):
    """Slow the original coordinated closure path within the existing dwell."""
    desired=physical.copy();commands=motor.copy();ff=np.zeros_like(motor)
    duration=clock[finish]-clock[begin];u=np.clip((clock[begin:finish+1]-clock[begin])/duration,0.,1.)
    delay=min(.45,.18*duration);bump=64*u**3*(1-u)**3
    rate=1-delay/duration*192*u**2*(1-u)**2*(1-2*u)
    source_clock=clock[begin:finish+1]-delay*bump
    assert rate.min()>0 and np.diff(source_clock).min()>0
    values=np.column_stack([np.interp(source_clock,clock,physical[:,j]) for j in active])
    sampled_motor=np.column_stack([np.interp(source_clock,clock,motor[:,j]) for j in active])
    old_ff=np.zeros_like(motor) if source_feedforward is None else source_feedforward
    sampled_ff=np.column_stack([np.interp(source_clock,clock,old_ff[:,j]) for j in active])
    compensation=rate[:,None]*sampled_ff
    take=np.ix_(np.arange(begin,finish+1),active)
    desired[take]=values;commands[take]=sampled_motor+(rate[:,None]-1)*sampled_ff;ff[take]=compensation
    for i in [begin,finish]:desired[i]=physical[i];commands[i]=motor[i];ff[i]=0.
    maximum=float(abs(np.diff(desired[:,active],axis=0)/np.diff(clock)[:,None]).max())
    return desired,commands,ff,dict(method='C2 monotone local clock warp of the complete original coordinated finger path; retain sampled source preload and rescale only attributed velocity feedforward',duration_s=float(duration),maximum_clock_delay_s=delay,minimum_source_clock_rate=float(rate.min()),maximum_source_clock_rate=float(rate.max()),maximum_physical_closing_speed_rad_s=maximum,all_post_closure_commands_bitwise_preserved=True,path_order_preserved=True,straight_joint_interpolation_not_used=True)


def main(acquisition_only=False):
    from .reference_diagnostics import RegisteredModel,digest
    from .stance_lock import audit
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['candidate','probe','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--case-data',help='Attributed full native trial required for acquisition contact timing')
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
    active=np.array([j for j,n in enumerate(data['finger_joint_names']) if any(str(n).startswith(s+'_') for s in c['active_hands'])])
    physical=data['finger_physical_joint_positions'];motor=data['finger_joint_positions']
    if acquisition_only:
        assert a.case_data
        case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data]
        assert case['reference_sha256']==c['reference_sha256'] and case['final_object_error_m']<.05
        trace=a.probe/case['data'];assert digest(trace)==case['data_sha256']
        anchor=float(c['retained_native_grasp']['anchor_time_s'])
        with np.load(trace) as z:
            stamps=z['time'];depth=np.maximum(0.,-z['native_contact_min_separation'])
            hand=np.array([any(str(n).startswith(s+'_hand_') for s in c['active_hands']) for n in raw['robot_contact_filter_bodies']])
            k=int(np.argmin(abs(stamps-anchor)));assert abs(stamps[k]-anchor)<1e-6 and depth[k,hand].max()<=.003
            assert z['object_environment_contact_force'][k,2]<.1*c['mass_kg']*9.81
            for s in c['active_hands']:
                ids=[j for j,n in enumerate(raw['robot_contact_filter_bodies']) if n.startswith(s+'_hand_')]
                assert np.linalg.norm(z['object_robot_force'][k,ids],axis=-1).sum()>.1
            before=stamps<anchor;selected=np.where(before[:,None]&hand[None],depth,0.)
            row,col=np.unravel_index(selected.argmax(),selected.shape);assert selected[row,col]>.003
            offending=raw['robot_contact_filter_bodies'][col];side,digit=offending.split('_hand_');digit=digit.split('_')[0]
            fingers=[j for j,n in enumerate(data['finger_joint_names']) if str(n).startswith(side+'_hand_'+digit+'_')]
            # Preserve successful thumb/opposing-finger acquisition paths.
            # A linear whole-hand closure can sweep an unrelated digit through
            # a rim even when only one measured chain needs slower loading.
            active=np.array(fingers,dtype=int)
            clock=data['time'];same=(abs(motor[:,fingers]-motor[0,fingers]).max(1)<.02)&(clock<stamps[row])&(clock>=anchor-4.)
            assert same.any();opening=int(np.flatnonzero(same)[-1])
            # Begin delaying while the selected digit is still on its open
            # plateau, so the clock slows before the measured contact spike.
            opening=max(0,opening-18)
            lift=np.flatnonzero((clock>clock[opening])&(data['object_pose_wxyz'][:,2]-np.median(data['object_pose_wxyz'][:15,2])>.01))
            assert len(lift);end=min(anchor-.2,float(clock[lift[0]])-.2)
            departure=int(np.flatnonzero(clock<=end+1e-9)[-1]);assert clock[departure]-clock[opening]>=1.
        desired,commands,compensation,timing=closure_channels(clock,physical,motor,active,opening,departure,gain,data.get('finger_velocity_feedforward_rad'))
        timing.update(worst_measured_acquisition_contact_s=float(stamps[row]),offending_body=offending,source_case_sha256=digest(trace),safe_grasp_anchor_s=anchor,first_reference_lift_s=float(clock[lift[0]]),other_digit_commands_bitwise_preserved=True)
    else:
        release=c['contact_release_evidence'];assert release['observed_supported_release'] and release['source_video_review']
        opening,departure=release['finger_opening_interval_frames']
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
    method=closure_channels.__doc__ if acquisition_only else __doc__
    evidence=dict(method=method,source_reference_sha256=c['reference_sha256'],source_gain_report_sha256=digest(a.probe/'report.json'),source_gain_report=str((a.probe/'report.json').resolve()),timing=timing,active_finger_names=data['finger_joint_names'][active].tolist(),body_scene_object_clock_unchanged=True,loaded_suffix_unchanged=acquisition_only,loaded_prefix_unchanged=not acquisition_only,native_gains_and_limits_unchanged=True,fresh_native_required=True)
    new=copy.deepcopy(manifest)
    for v in new['clips']:
        path=outrefs/v['reference']
        if v['clip']!=a.clip:path.symlink_to((refs/v['reference']).resolve());continue
        feedforward=data.get('finger_velocity_feedforward_rad',np.zeros_like(commands)).copy()
        take=np.ix_(np.arange(opening,departure+1),active);feedforward[take]=compensation[take]
        data.update(finger_physical_joint_positions=desired,finger_joint_positions=commands,finger_velocity_feedforward_rad=feedforward)
        if 'finger_loaded_motor_offset_fraction' in data and not acquisition_only:
            fade=1-smooth((data['time'][opening:departure+1]-data['time'][opening])/.15)
            field=data['finger_loaded_motor_offset_fraction']
            field[opening:departure+1]=fade.reshape((-1,)+(1,)*(field.ndim-1))
        np.savez(path,**data)
        stage='supported_acquisition' if acquisition_only else 'supported_opening'
        v['previous_finger_motor_reference_before_'+stage]=v.get('finger_motor_reference')
        v.update(reference_sha256=digest(path),finger_motor_reference=dict(method=method,physical_audit_channel='finger_physical_joint_positions',controller_channel='finger_joint_positions',velocity_feedforward=dict(kd_over_kp_seconds=gain.tolist()),normalization=evidence))
        v[stage+'_normalization']=evidence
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
