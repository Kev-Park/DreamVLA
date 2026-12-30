"""Materialize a smooth acceleration-informed transport clock.

Preserve the reconstructed spatial path and explicit source-video clock. Slow
locally around large object accelerations, recompute actuator damping feedforward
for the new pace, and retain contact preload separately. This is a timing
hypothesis requiring fresh geometry, continuity, visual and native pickup checks;
the estimated acceleration is not an executable-dynamics certificate.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
from scipy.spatial.transform import Rotation,Slerp
from .reference_diagnostics import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['assets','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);a=p.parse_args()
    b=json.loads(a.assets.read_text());refs=Path(b['reference_dir']);m=json.loads((refs/'manifest.json').read_text());c=next(c for c in m['clips'] if c['clip']==a.clip);f=refs/c['reference'];assert digest(f)==c['reference_sha256']
    assert c.get('finger_motor_reference') and 'velocity_feedforward' in c['finger_motor_reference']
    with np.load(f) as z:old={k:z[k].copy() for k in z.files}
    t=old['time'];P=old['object_pose_wxyz'][:,:3];acceleration=np.linalg.norm(np.gradient(np.gradient(P,t,axis=0),t,axis=0),axis=1)
    dilation=gaussian_filter1d(maximum_filter1d(np.sqrt(np.maximum(1.,acceleration/2.5)),11),2.)
    warped=np.r_[0.,np.cumsum((dilation[1:]+dilation[:-1])*np.diff(t)/2)]
    assert warped[-1]<11.8,'Local transport timing exceeds the existing 12-second training horizon; revise the trajectory instead'
    clock=np.arange(int(np.ceil(warped[-1]*30))+1)/30;source=np.interp(clock,warped,t);arrays={}
    for k,v in old.items():
        if k=='time':arrays[k]=clock;continue
        if v.ndim and len(v)==len(t) and v.dtype.kind in 'fiu':
            if k.endswith('pose_wxyz') and v.ndim==2 and v.shape[1]==7:
                xyz=np.stack([np.interp(source,t,v[:,j]) for j in range(3)],-1);q=Slerp(t,Rotation.from_quat(v[:,[4,5,6,3]]))(source).as_quat()[:,[3,0,1,2]];arrays[k]=np.c_[xyz,q]
            else:
                flat=v.reshape(len(t),-1);arrays[k]=np.stack([np.interp(source,t,flat[:,j]) for j in range(flat.shape[1])],-1).reshape(len(clock),*v.shape[1:])
        else:arrays[k]=v.copy()
    gain=np.array(c['finger_motor_reference']['velocity_feedforward']['kd_over_kp_seconds'])
    loaded=old['finger_joint_positions']-old['finger_physical_joint_positions']-old['finger_velocity_feedforward_rad']
    offset=np.stack([np.interp(source,t,loaded[:,j]) for j in range(14)],-1)
    ff=np.gradient(arrays['finger_physical_joint_positions'],clock,axis=0)*gain
    arrays['finger_velocity_feedforward_rad']=ff;arrays['finger_joint_positions']=arrays['finger_physical_joint_positions']+offset+ff
    np.testing.assert_allclose(arrays['object_pose_wxyz'][[0,-1]],old['object_pose_wxyz'][[0,-1]],atol=1e-10)
    assert np.diff(arrays['source_video_time_s']).min()>-1e-9
    after=np.linalg.norm(np.gradient(np.gradient(arrays['object_pose_wxyz'][:,:3],clock,axis=0),clock,axis=0),axis=1)
    def forward(x):return float(np.interp(x,t,warped))
    def frame(i):return int(round(forward(i/30)*30))
    evidence=dict(method=__doc__,source_assets_sha256=digest(a.assets),source_reference=str(f.resolve()),source_reference_sha256=digest(f),source_duration_s=float(t[-1]),duration_s=float(clock[-1]),acceleration_scale_m_s2=2.5,maximum_time_dilation=float(dilation.max()),original_peak_object_acceleration_m_s2=float(acceleration.max()),candidate_peak_object_acceleration_m_s2=float(after.max()),spatial_path_preserved_up_to_resampling=True,source_video_clock_preserved=True,feedforward_recomputed_for_new_physical_velocity=True,contact_preload_resampled_separately=True,physics_and_controller_unchanged=True,requires_fresh_native_replay=True)
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';outrefs.mkdir();new=copy.deepcopy(m)
    for v in new['clips']:
        target=outrefs/v['reference']
        if v['clip']!=a.clip:target.symlink_to((refs/v['reference']).resolve());continue
        np.savez(target,**arrays);v.update(reference_sha256=digest(target),frames=len(clock),last_timestamp_s=float(clock[-1]),contact_interval=[frame(x) for x in v['contact_interval']],motion_revision_interval_frames=[0,len(clock)-1],transport_time_warp=evidence)
        release=v.get('contact_release_evidence')
        if release:
            release['finger_opening_interval_frames']=[frame(x) for x in release['finger_opening_interval_frames']]
            for key in ['neutral_return_frame','revision_start_frame']:
                if key in release:release[key]=frame(release[key])
        for key in ['grasp_motion_targets','grasp_posture_lock','native_tracking_clearance']:
            if key in v:v.setdefault('superseded_timing_bound_specs',[]).append(dict(field=key,evidence=v.pop(key)))
        v['finger_motor_reference']['transport_time_warp']=evidence
    for profile in b['pickup_probe']['profiles']:
        prior=profile.get('per_clip_timing',{}).get(a.clip,profile)
        assert prior.get('playback_rate',profile.get('playback_rate',1.))==1.
        end=c['contact_interval'][0]/30+prior.get('time_offset_s',0.);begin=end-prior.get('ramp_duration_s',.65)
        timing=dict(prior);timing.pop('per_clip_timing',None);timing.pop('per_clip',None)
        timing.update(time_offset_s=forward(end)-frame(c['contact_interval'][0])/30,ramp_duration_s=max(1/30,forward(end)-forward(begin)),playback_rate=1.)
        profile.setdefault('per_clip_timing',{})[a.clip]=timing
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,transport_time_warp=evidence),indent=2));print('TRANSPORT_TIME_WARP',a.clip,evidence,flush=True)


if __name__=='__main__':main()
