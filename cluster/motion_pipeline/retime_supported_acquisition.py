"""Add actuator time at a geometrically supported pre-lift pose.

Preserve the spatial body/object paths and explicit source-video clock through a
smooth stop, dwell and restart. This is a reconstruction timing proposal, never
artificial support or pickup qualification. Native physics stays unchanged.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from .reference_diagnostics import RegisteredModel,digest
from .retime_contact_settling import integral_smooth


def warped_clock(old_clock,anchor,hold,shoulder=.2):
    clock=np.arange(int(np.ceil((old_clock[-1]+hold+2*shoulder)*30))+1)/30
    first=anchor-shoulder;stop=anchor+shoulder;restart=stop+hold;end=restart+2*shoulder
    assert first>0 and anchor<old_clock[-1]-shoulder
    source=clock.copy();take=(clock>=first)&(clock<stop);u=(clock[take]-first)/(2*shoulder)
    source[take]=first+2*shoulder*(u-integral_smooth(u))
    take=(clock>=stop)&(clock<=restart);source[take]=anchor
    take=(clock>restart)&(clock<end);u=(clock[take]-restart)/(2*shoulder);source[take]=anchor+2*shoulder*integral_smooth(u)
    take=clock>=end;source[take]=clock[take]-hold-2*shoulder
    return clock,np.clip(source,old_clock[0],old_clock[-1])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['references','assets','proposal','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();proposal=json.loads(a.proposal.read_text());assert proposal['qualified'] is False
    manifest=json.loads((a.references/'manifest.json').read_text());c=next(c for c in manifest['clips'] if c['clip']==proposal['clip'])
    model=RegisteredModel(a.references,c);t,Q,O,names=model.load()
    from .grip_initialization import read
    _,_,_,held_object,_,_=read(a.proposal,names,c['clip'])
    from .observed_acquisition_path import plan
    seconds=max(plan(held_object,names,side,proposal['observed_acquisition_path'])[2]['minimum_duration_s'] for side in c['active_hands'])
    moving=np.flatnonzero(np.linalg.norm(O[:,:3]-np.median(O[:min(15,len(O)),:3],axis=0),axis=1)>.008)
    assert len(moving) and moving[0]>10
    motion_frame=int(moving[0]);support=None
    # The 8-mm motion threshold is not a support threshold. Select the last
    # actually supported reference pose before motion, rather than freezing
    # a prop that has already risen a few millimeters off its support.
    for index in range(motion_frame-1,10,-1):
        model.pose(Q[index],O[index],names,collisions=False)
        points=np.concatenate([model.vertices(g) for g in model.object_geoms]);bottom=float(points[:,2].min())
        support='world floor' if -.001<=bottom<=.003 else None
        if not support:
            for g,k in enumerate(model.kinds):
                if k!='room' or not model.enabled(g):continue
                try:v=model.vertices(g)
                except ValueError:continue
                within=np.all(points[:,:2].max(0)>=v[:,:2].min(0)) and np.all(points[:,:2].min(0)<=v[:,:2].max(0))
                if within and abs(bottom-v[:,2].max())<=.003:support=model.m.geom(g).name;break
        if support:break
    assert support,'The proposed dwell is not geometrically supported; do not add a floating pause'
    anchor=float(t[index])
    hold=np.ceil((seconds+.1)*30)/30;clock,source=warped_clock(t,anchor,hold)
    with np.load(a.references/c['reference']) as z:old={k:z[k].copy() for k in z.files}
    arrays={}
    for k,v in old.items():
        if k=='time':arrays[k]=clock;continue
        if k=='source_video_time_s':continue
        if v.ndim and len(v)==len(t) and v.dtype.kind in 'fiu':
            if k.endswith('pose_wxyz') and v.ndim==2 and v.shape[1]==7:
                xyz=np.column_stack([np.interp(source,t,v[:,j]) for j in range(3)]);q=Slerp(t,Rotation.from_quat(v[:,[4,5,6,3]]))(source).as_quat()[:,[3,0,1,2]];arrays[k]=np.c_[xyz,q]
            else:
                flat=v.reshape(len(t),-1);arrays[k]=np.column_stack([np.interp(source,t,flat[:,j]) for j in range(flat.shape[1])]).reshape(len(clock),*v.shape[1:])
        else:arrays[k]=v.copy()
    arrays['source_video_time_s']=np.interp(source,t,old.get('source_video_time_s',t))
    unique,ids=np.unique(np.round(source,10),return_index=True)
    frame=lambda i:int(round(np.interp(i/30,unique,clock[ids])*30))
    evidence=dict(method=__doc__,source_reference_sha256=c['reference_sha256'],source_assets_sha256=digest(a.assets),source_proposal_sha256=digest(a.proposal),anchor_frame=index,anchor_time_s=anchor,dwell_seconds=float(hold),geometric_support=support,object_bottom_world_m=bottom,source_duration_s=float(t[-1]),duration_s=float(clock[-1]),spatial_paths_preserved_up_to_resampling=True,source_video_clock_explicit=True,physics_unchanged=True,fresh_full_native_replay_required=True)
    evidence['dwell_motion_interval_s']=[anchor+.2,anchor+.2+float(hold)]
    a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';refs.mkdir();new=copy.deepcopy(manifest)
    for v in new['clips']:
        f=refs/v['reference']
        if v['clip']!=c['clip']:f.symlink_to((a.references/v['reference']).resolve());continue
        np.savez(f,**arrays);v.update(reference_sha256=digest(f),frames=len(clock),last_timestamp_s=float(clock[-1]),contact_interval=[frame(i) for i in v['contact_interval']],motion_revision_interval_frames=[0,len(clock)-1],supported_acquisition_retiming=evidence)
        release=v.get('contact_release_evidence')
        if release:
            release['finger_opening_interval_frames']=[frame(i) for i in release['finger_opening_interval_frames']]
            for k in ['neutral_return_frame','revision_start_frame']:
                if k in release:release[k]=frame(release[k])
        for k in ['grasp_motion_targets','grasp_posture_lock','native_tracking_clearance']:
            if k in v:v.setdefault('superseded_timing_bound_specs',[]).append(dict(field=k,evidence=v.pop(k)))
    (refs/'manifest.json').write_text(json.dumps(new,indent=2));bundle=json.loads(a.assets.read_text());bundle['reference_dir']=str(refs.resolve());bundle['supported_acquisition_retiming']=evidence
    for k in list(bundle):
        if k.startswith('grasp_') or k in ['pickup_probe','full_pickup_validation','isolated_fixture_not_eligible_for_training']:bundle.pop(k)
    (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,supported_acquisition_retiming=evidence),indent=2));print('SUPPORTED_ACQUISITION_TIME',evidence,flush=True)


if __name__=='__main__':main()
