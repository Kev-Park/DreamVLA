"""Materialize a smooth settling dwell in an already fitted grasp trajectory.

Use the attributed grasp-frame annotation and motor-reference proposal.
Track the fitted physical approach before applying its attributed contact preload
during the supported dwell. Bake that exact preload into the existing 14 motor
references; the qualification replay uses zero six-axis residual corrections.
Retain the body poses, independent object path and task ordering. Slow smoothly
to a stop, wait for hand actuation/contact to settle, then resume smoothly.
No physics, policy interface, mass, reward, or artificial support changes.
The source-video clock is explicit and every result needs a new native replay.
"""
import argparse, copy, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from .reference_diagnostics import digest


def gain_report(static_file, plan):
    """Follow a geometric packet to its measured gains, never a certificate."""
    if plan.get('grip_source_kind')!='unqualified_geometric_initialization':
        return static_file.parent/'report.json'
    packet=static_file.with_suffix('.json')
    assert digest(packet)==plan['grip_initialization_sha256']
    doc=json.loads(packet.read_text())
    assert doc['schema']=='geometric_grip_initialization_v1' and doc['qualified'] is False
    assert doc['state_sha256']==digest(static_file)
    report=Path(doc['source_native_report'])
    assert digest(report)==doc['source_native_report_sha256']
    source=json.loads(report.read_text())
    assert source['complete'] and not source.get('prescribed_body_constraint_diagnostic')
    return report


def integral_smooth(u):
    return 2.5*u**4-3*u**5+u**6


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ['assets','output']:p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--settle-seconds',type=float,default=1.)
    p.add_argument('--motion-rate',type=float,default=1.,help='Materialized motion pace; all poses and the source-video clock remain attributed')
    a=p.parse_args();assert .3<=a.settle_seconds<=2. and .25<=a.motion_rate<=1.
    bundle=json.loads(a.assets.read_text());refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());clip,=[c for c in manifest['clips'] if c['clip']==a.clip]
    assert clip.get('finger_motor_reference'),'Retiming requires an attributed motor-reference export'
    spec=clip['grasp_motion_targets'];metadata=Path(spec['metadata']);plan=json.loads(metadata.read_text());assert digest(spec['path'])==spec['sha256']
    source=refs/clip['reference'];assert digest(source)==clip['reference_sha256']
    with np.load(source) as z:old={k:z[k].copy() for k in z.files}
    old_clock=old['time'];anchor=plan['grasp_frame']/30;shoulder=.2;hold=a.settle_seconds
    assert shoulder<anchor<old_clock[-1]-shoulder
    end=old_clock[-1]+hold+2*shoulder;clock=np.arange(int(np.ceil(end/a.motion_rate*30))+1)/30
    base_clock=clock*a.motion_rate
    first=anchor-shoulder;stop=anchor+shoulder;restart=stop+hold;resumed=restart+2*shoulder
    source_clock=base_clock.copy()
    take=(base_clock>=first)&(base_clock<stop);u=(base_clock[take]-first)/(2*shoulder);source_clock[take]=first+2*shoulder*(u-integral_smooth(u))
    take=(base_clock>=stop)&(base_clock<=restart);source_clock[take]=anchor
    take=(base_clock>restart)&(base_clock<resumed);u=(base_clock[take]-restart)/(2*shoulder);source_clock[take]=anchor+2*shoulder*integral_smooth(u)
    take=base_clock>=resumed;source_clock[take]=base_clock[take]-hold-2*shoulder
    source_clock=np.clip(source_clock,old_clock[0],old_clock[-1]);assert np.diff(source_clock).min()>-1e-10
    stop/=a.motion_rate;restart/=a.motion_rate;hold/=a.motion_rate;shoulder/=a.motion_rate
    unique,indices=np.unique(np.round(source_clock,10),return_index=True)
    def forward(stamp):return float(np.interp(stamp,unique,clock[indices]))
    def frame(index):return int(round(forward(index/30)*30))
    arrays={}
    for name,value in old.items():
        if name=='time':arrays[name]=clock;continue
        if name=='source_video_time_s':continue
        if value.ndim and len(value)==len(old_clock) and value.dtype.kind in 'fiu' and name not in ['body_joint_names','finger_joint_names']:
            if name.endswith('pose_wxyz') and value.ndim==2 and value.shape[1]==7:
                position=np.stack([np.interp(source_clock,old_clock,value[:,j]) for j in range(3)],-1)
                rotation=Slerp(old_clock,Rotation.from_quat(value[:,[4,5,6,3]]))(source_clock).as_quat()[:,[3,0,1,2]];arrays[name]=np.c_[position,rotation]
            else:
                flat=value.reshape(len(old_clock),-1);arrays[name]=np.stack([np.interp(source_clock,old_clock,flat[:,j]) for j in range(flat.shape[1])],-1).reshape((len(clock),*value.shape[1:]))
        else:arrays[name]=value
    arrays['source_video_time_s']=np.interp(source_clock,old_clock,old.get('source_video_time_s',old_clock))
    assert 'finger_physical_joint_positions' in arrays
    native=plan['native_case'];static_file=Path(native['data']);assert digest(static_file)==native['data_sha256']
    with np.load(static_file) as z:
        static_physical=np.median(z['qpos'][-10:,36:],axis=0);static_command=z['finger_target'].copy()
        np.testing.assert_array_equal(z['joint_names'][-14:],arrays['finger_joint_names'])
    assert static_command.shape==(14,)
    preload=static_command-static_physical
    static_report=gain_report(static_file,plan);native_report=json.loads(static_report.read_text())
    np.testing.assert_array_equal(native_report['joint_names'][-14:],arrays['finger_joint_names'])
    gains=native_report['finger_dof_properties'];kp=np.array(gains['joint_stiffness']);kd=np.array(gains['joint_damping'])
    assert kp.shape==kd.shape and kp.shape[1]==14 and (kp>0).all()
    np.testing.assert_allclose(kp,np.tile(kp[0],(len(kp),1)));np.testing.assert_allclose(kd,np.tile(kd[0],(len(kd),1)))
    # The existing position drive has a zero velocity target. Its damping
    # otherwise produces approximately (kd/kp)*qdot of free-motion lag. Bake
    # the analytical compensation into the reference, not a new controller.
    # Static load compensation is inappropriate before the hand has entered
    # the grasp. First settle at the fitted physical pose on natural support,
    # then apply the separately tested pressure target without moving the object.
    u=np.clip((clock-(stop+.2*hold))/(.7*hold),0.,1.);strength=u*u*u*(10+u*(-15+6*u))
    release_load=np.ones(len(clock))
    if clip.get('contact_release_evidence'):
        lo,hi=[forward(x/30) for x in clip['contact_release_evidence']['finger_opening_interval_frames']]
        u=np.clip((clock-lo)/(hi-lo),0.,1.);strength*=1-u*u*u*(10+u*(-15+6*u))
        # The measured offset balances a loaded object. Remove it promptly
        # during observed load transfer; keep the physical opening trajectory
        # and its ordinary damping compensation independent of that offset.
        v=np.clip((clock-lo)/min(.15,(hi-lo)/3),0.,1.);release_load=1-v*v*v*(10+v*(-15+6*v))
    lift=arrays['object_pose_wxyz'][:,2]-np.median(arrays['object_pose_wxyz'][:min(15,len(clock)),2])
    v=np.clip((lift-.0005)/.0045,0.,1.);carried=np.maximum.accumulate(v*v*v*(10+v*(-15+6*v)))
    assert carried.max()==1.,'The pickup reference has no upward lift from its initial support'
    loaded_strength=strength*carried*release_load
    active=np.array([any(str(n).startswith(s+'_') for s in clip['active_hands']) for n in arrays['finger_joint_names']])
    fitted_physical=arrays['finger_physical_joint_positions'].copy()
    # The geometric fit may have used a small posture tolerance around the
    # screened static grasp. Reusing its old preload at a changed posture is
    # not the same motor command. Reconcile to the measured settled posture
    # during the pressure ramp, so steady hold reproduces the tested command.
    correction=static_physical[None,:]-fitted_physical
    if clip.get('contact_release_evidence'):
        # Register the loaded posture, not the entire opening curve. Blending
        # each opening pose back toward the static closed pose would apply the
        # release easing twice and delay opening while the wrist withdraws.
        release_at=forward(clip['contact_release_evidence']['finger_opening_interval_frames'][0]/30)
        at_release=np.array([np.interp(release_at,clock,fitted_physical[:,j]) for j in range(14)])
        correction[clock>=release_at]=static_physical-at_release
    arrays['finger_physical_joint_positions'][:,active]=fitted_physical[:,active]+strength[:,None]*correction[:,active]
    physical_velocity=np.gradient(arrays['finger_physical_joint_positions'],clock,axis=0)
    feedforward=physical_velocity*(kd[0]/kp[0])[None,:]
    arrays['finger_velocity_feedforward_rad']=feedforward
    arrays['finger_joint_positions'][:,active]=arrays['finger_physical_joint_positions'][:,active]+feedforward[:,active]+loaded_strength[:,None]*preload[None,active]
    arrays['finger_loaded_motor_offset_fraction']=loaded_strength
    steady=np.flatnonzero((loaded_strength[1:-1]==1.)&(loaded_strength[:-2]==1.)&(loaded_strength[2:]==1.))+1
    assert len(steady)>3
    # Native samples are float32. Subtracting their measured physical posture
    # and adding it back in float64 can differ by one float32 ulp.
    np.testing.assert_allclose(arrays['finger_joint_positions'][np.ix_(steady,np.flatnonzero(active))],np.tile(static_command[active],(len(steady),1)),atol=1e-7,rtol=0.)
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';outrefs.mkdir();new=copy.deepcopy(manifest)
    for c in new['clips']:
        dest=outrefs/c['reference']
        if c['clip']!=a.clip:dest.symlink_to((refs/c['reference']).resolve());continue
        np.savez(dest,**arrays);c.update(reference_sha256=digest(dest),frames=len(clock),last_timestamp_s=float(clock[-1]),contact_interval=[frame(x) for x in c['contact_interval']])
        original_release=copy.deepcopy(c.get('contact_release_evidence'))
        if original_release:
            release=c['contact_release_evidence'];release['finger_opening_interval_frames']=[frame(x) for x in release['finger_opening_interval_frames']]
            for key in ['neutral_return_frame','revision_start_frame']:
                if key in release:release[key]=frame(release[key])
        c['motion_revision_interval_frames']=[0,len(clock)-1]
        c['contact_settling_retiming']=dict(method=__doc__,source_reference=str(source.resolve()),source_reference_sha256=digest(source),source_grasp_metadata_sha256=digest(metadata),source_grasp_frame=plan['grasp_frame'],uniform_motion_rate=a.motion_rate,settle_seconds=hold,stop_transition_seconds=2*shoulder,resume_transition_seconds=2*shoulder,new_pause_interval_seconds=[stop,restart],source_contact_interval=clip['contact_interval'],source_release_annotations=original_release,source_video_clock_field='source_video_time_s',new_reference_clock_field='time',requires_native_replay=True)
        c['previous_motor_reference_export']=c['finger_motor_reference']
        c['finger_motor_reference']=dict(method=__doc__,source_static_data=str(static_file.resolve()),source_static_data_sha256=digest(static_file),command_minus_settled_physical_rad=preload.tolist(),preload_starts_at_motion_time_s=stop+.2*hold,preload_full_by_motion_time_s=restart-.1*hold,physical_audit_channel='finger_physical_joint_positions',controller_channel='finger_joint_positions',six_axis_controls_baked_into_motor_reference=True,qualification_actor_residual=[0.]*6,requires_fresh_native_full_motion_test=True)
        c['finger_motor_reference']['source_grip_kind']=plan.get('grip_source_kind','native_grasp_measurement')
        c['finger_motor_reference']['qualification_inherited']=False
        c['finger_motor_reference']['velocity_feedforward']=dict(source_gain_report=str(static_report.resolve()),source_gain_report_sha256=digest(static_report),kd_over_kp_seconds=(kd[0]/kp[0]).tolist(),maximum_command_correction_rad=float(abs(feedforward).max()),method='Existing zero-velocity-target PD drive: add damping/stiffness times desired physical joint velocity to its position reference. No gain or control-law change; native clamp and effort/velocity limits remain authoritative.')
        c['finger_motor_reference']['loaded_offset_schedule']=dict(method='Schedule the measured loaded motor/physical offset with reference lift-off; do not apply an object-weight offset during the unloaded acquisition dwell. Hysteresis retains load compensation through transport; observed release removes it. Fresh native validation required.',initial_support_height_m=float(np.median(arrays['object_pose_wxyz'][:min(15,len(clock)),2])),lift_ramp_m=[.0005,.005],release_offset_removal_seconds=float(min(.15,(hi-lo)/3)) if clip.get('contact_release_evidence') else None,offset_fraction_field='finger_loaded_motor_offset_fraction',first_full_offset_time_s=float(clock[np.flatnonzero(loaded_strength==1.)[0]]),unloaded_dwell_motor_offset_zero=bool((loaded_strength[(clock>=stop)&(clock<=restart)]==0.).all()),physics_gains_and_control_law_unchanged=True)
        c['finger_motor_reference']['screened_posture_reconciliation']=dict(maximum_physical_posture_change_rad=float(abs(arrays['finger_physical_joint_positions']-fitted_physical).max()),steady_motor_command_matches_screened_static=True,steady_samples_checked=len(steady),method='Blend from fitted physical posture to its measured native settled grasp during preload. Steady virtual position targets equal the screened motor commands, rather than an untested preload rebase onto a changed finger posture.')
        for key in ['grasp_motion_targets','grasp_posture_lock','native_tracking_clearance']:
            if key in c:c.setdefault('superseded_timing_bound_specs',[]).append(dict(field=key,evidence=c.pop(key)))
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));bundle['reference_dir']=str(outrefs.resolve())
    # Retain the source hand controls in motion time, with their old ramp
    # endpoints mapped through the same materialized clock.
    new_clip=next(c for c in new['clips'] if c['clip']==a.clip)
    for profile in bundle['pickup_probe']['profiles']:
        prior=profile.get('per_clip_timing',{}).get(a.clip,profile);assert prior.get('playback_rate',profile.get('playback_rate',1.))==1.
        old_end=clip['contact_interval'][0]/30+prior.get('time_offset_s',0.);old_begin=old_end-prior.get('ramp_duration_s',.65)
        timing=dict(prior);timing.pop('per_clip_timing',None);timing.pop('per_clip',None)
        timing.update(time_offset_s=forward(old_end)-new_clip['contact_interval'][0]/30,ramp_duration_s=max(1/30,forward(old_end)-forward(old_begin)),playback_rate=1.)
        profile.setdefault('per_clip_timing',{})[a.clip]=timing
        profile.setdefault('per_clip',{})[a.clip]=[0.]*8
    if 'motor_reference_export' in bundle['pickup_probe']:
        bundle['pickup_probe']['previous_motor_reference_export']=bundle['pickup_probe'].pop('motor_reference_export')
    bundle['pickup_probe']['delayed_preload_motor_reference']=new_clip['finger_motor_reference']
    (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,clip=a.clip,source_duration_s=float(old_clock[-1]),duration_s=float(clock[-1]),source_clock_monotonic=True,object_path_preserved_up_to_resampling=True,timing=new_clip['contact_settling_retiming']),indent=2));print('CONTACT_SETTLING_MATERIALIZED',a.clip,len(clock),flush=True)


if __name__=='__main__':main()
