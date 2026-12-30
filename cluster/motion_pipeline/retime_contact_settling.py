"""Materialize a smooth settling dwell in an already fitted grasp trajectory.

Use the attributed grasp-frame annotation and screened motor-reference export.
Retain the same poses, independent object path and task ordering. Slow smoothly
to a stop, wait for hand actuation/contact to settle, then resume smoothly.
No physics, policy interface, mass, reward, or artificial support changes.
The source-video clock is explicit and every result needs a new native replay.
"""
import argparse, copy, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from .reference_diagnostics import digest


def integral_smooth(u):
    return 2.5*u**4-3*u**5+u**6


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ['assets','output']:p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--settle-seconds',type=float,default=1.)
    a=p.parse_args();assert .3<=a.settle_seconds<=2.
    bundle=json.loads(a.assets.read_text());refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());clip,=[c for c in manifest['clips'] if c['clip']==a.clip]
    assert clip.get('finger_motor_reference'),'Retiming requires an attributed screened motor-reference export'
    spec=clip['grasp_motion_targets'];metadata=Path(spec['metadata']);plan=json.loads(metadata.read_text());assert digest(spec['path'])==spec['sha256']
    source=refs/clip['reference'];assert digest(source)==clip['reference_sha256']
    with np.load(source) as z:old={k:z[k].copy() for k in z.files}
    old_clock=old['time'];anchor=plan['grasp_frame']/30;shoulder=.2;hold=a.settle_seconds
    assert shoulder<anchor<old_clock[-1]-shoulder
    end=old_clock[-1]+hold+2*shoulder;clock=np.arange(int(np.ceil(end*30))+1)/30
    first=anchor-shoulder;stop=anchor+shoulder;restart=stop+hold;resumed=restart+2*shoulder
    source_clock=clock.copy()
    take=(clock>=first)&(clock<stop);u=(clock[take]-first)/(2*shoulder);source_clock[take]=first+2*shoulder*(u-integral_smooth(u))
    take=(clock>=stop)&(clock<=restart);source_clock[take]=anchor
    take=(clock>restart)&(clock<resumed);u=(clock[take]-restart)/(2*shoulder);source_clock[take]=anchor+2*shoulder*integral_smooth(u)
    take=clock>=resumed;source_clock[take]=clock[take]-hold-2*shoulder
    source_clock=np.clip(source_clock,old_clock[0],old_clock[-1]);assert np.diff(source_clock).min()>-1e-10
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
        c['contact_settling_retiming']=dict(method=__doc__,source_reference=str(source.resolve()),source_reference_sha256=digest(source),source_grasp_metadata_sha256=digest(metadata),source_grasp_frame=plan['grasp_frame'],settle_seconds=hold,stop_transition_seconds=2*shoulder,resume_transition_seconds=2*shoulder,new_pause_interval_seconds=[stop,restart],source_contact_interval=clip['contact_interval'],source_release_annotations=original_release,source_video_clock_field='source_video_time_s',new_reference_clock_field='time',requires_native_replay=True)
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
    (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,clip=a.clip,source_duration_s=float(old_clock[-1]),duration_s=float(clock[-1]),source_clock_monotonic=True,object_path_preserved_up_to_resampling=True,timing=new_clip['contact_settling_retiming']),indent=2));print('CONTACT_SETTLING_MATERIALIZED',a.clip,len(clock),flush=True)


if __name__=='__main__':main()
