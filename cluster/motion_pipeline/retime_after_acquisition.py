"""Slow transport smoothly after an independently checked native acquisition.

Keep the complete acquisition prefix bitwise, then resample the same spatial
body, physical-hand, motor and object paths on a slower clock. No supports,
attachments, controller changes or inherited qualification are introduced.
The explicit source-video clock remains available for synchronized review.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def transport_clock(old, anchor, rate, shoulder=.5):
    assert 0 < rate < 1 and old[0] < anchor < old[-1]-shoulder
    assert abs(anchor*30-round(anchor*30)) < 1e-8
    duration=anchor+shoulder+(old[-1]-anchor-(1+rate)*shoulder/2)/rate
    clock=np.arange(int(np.ceil(duration*30))+1)/30
    x=np.maximum(0.,clock-anchor);u=np.clip(x/shoulder,0.,1.)
    integral=u**6-3*u**5+2.5*u**4
    source=np.where(x<shoulder,anchor+x-(1-rate)*shoulder*integral,
                    anchor+(1+rate)*shoulder/2+rate*(x-shoulder))
    source[clock<=anchor]=clock[clock<=anchor]
    return clock,np.clip(source,old[0],old[-1])


def resample(data, clock, source, anchor):
    old=data['time'];out={};prefix=int(round(anchor*30))+1
    np.testing.assert_allclose(old[:prefix],clock[:prefix],atol=1e-12)
    for key,value in data.items():
        if key=='time':out[key]=clock;continue
        if key=='source_video_time_s':continue
        if value.ndim and len(value)==len(old) and value.dtype.kind in 'fiu':
            if key.endswith('pose_wxyz') and value.ndim==2 and value.shape[1]==7:
                xyz=np.column_stack([np.interp(source,old,value[:,j]) for j in range(3)])
                q=Slerp(old,Rotation.from_quat(value[:,[4,5,6,3]]))(source).as_quat()[:,[3,0,1,2]]
                result=np.c_[xyz,q]
            else:
                flat=value.reshape(len(old),-1)
                result=np.column_stack([np.interp(source,old,flat[:,j]) for j in range(flat.shape[1])]).reshape(len(clock),*value.shape[1:])
            result[:prefix]=value[:prefix]
            out[key]=result
        else:out[key]=value.copy()
    out['source_video_time_s']=np.interp(source,old,data.get('source_video_time_s',old))
    out['source_video_time_s'][:prefix]=data.get('source_video_time_s',old)[:prefix]
    return out


def main():
    from .reference_diagnostics import digest
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['candidate','probe','audit','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True)
    p.add_argument('--anchor',type=float,required=True);p.add_argument('--rate',type=float,default=.5)
    a=p.parse_args();raw=json.loads((a.probe/'report.json').read_text())
    checked=json.loads(a.audit.read_text());assert raw['complete'] and checked['task_motion_screen_passed']
    case,=[c for c in raw['cases'] if c['clip']==a.clip and c['data']==a.case_data]
    from .refinement_evidence import original_zero_control_motor_history
    original_zero_control_motor_history(np.zeros((1,14)),case['profile'])
    assert digest(a.probe/case['data'])==case['data_sha256']==checked['raw_data_sha256']
    assert digest(a.probe/'report.json')==checked['raw_report_sha256']
    bundle=json.loads((a.candidate/'bundle.json').read_text());refs=Path(bundle['reference_dir'])
    manifest=json.loads((refs/'manifest.json').read_text());c=next(v for v in manifest['clips'] if v['clip']==a.clip)
    assert digest(refs/c['reference'])==c['reference_sha256']==case['reference_sha256']
    with np.load(a.probe/case['data']) as z:
        prefix=z['time']<=a.anchor+1e-9
        assert prefix.any() and z['time'][-1]>a.anchor
        hand=np.array([any(n.startswith(s+'_hand_') or n in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in c['active_hands']) for n in raw['robot_contact_filter_bodies']])
        depth=np.maximum(0.,-z['native_contact_min_separation'][prefix])
        assert depth[:,hand].max()<=.003 and depth[:,~hand].max()<=.001
    with np.load(a.audit.parent/'support_contact_masks.npz') as z:
        k=int(np.argmin(abs(z['time']-a.anchor)))
        assert abs(z['time'][k]-a.anchor)<1e-6
        assert z['required_hand_contact'][k] and z['unsupported_carry'][k] and z['object_error_m'][k]<.05
    with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
    clock,source=transport_clock(data['time'],a.anchor,a.rate);arrays=resample(data,clock,source,a.anchor)
    evidence=dict(method=__doc__,source_reference_sha256=c['reference_sha256'],source_raw_sha256=case['data_sha256'],
                  source_audit_sha256=digest(a.audit),anchor_time_s=a.anchor,transport_rate=a.rate,
                  shoulder_s=.5,original_duration_s=float(data['time'][-1]),duration_s=float(clock[-1]),
                  acquisition_prefix_bitwise_preserved=True,spatial_paths_preserved_up_to_resampling=True,
                  source_video_clock_explicit=True,native_physics_and_motor_law_unchanged=True,
                  qualification_inherited=False,fresh_native_required=True)
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';outrefs.mkdir()
    unique,ids=np.unique(source,return_index=True)
    frame=lambda i:int(round(np.interp(i/30,unique,clock[ids])*30))
    new=copy.deepcopy(manifest)
    for v in new['clips']:
        f=outrefs/v['reference']
        if v['clip']!=a.clip:f.symlink_to((refs/v['reference']).resolve());continue
        np.savez(f,**arrays);v.update(reference_sha256=digest(f),frames=len(clock),last_timestamp_s=float(clock[-1]),
            contact_interval=[frame(i) for i in v['contact_interval']],post_acquisition_retiming=evidence)
        release=v.get('contact_release_evidence',{})
        if 'finger_opening_interval_frames' in release:release['finger_opening_interval_frames']=[frame(i) for i in release['finger_opening_interval_frames']]
        for key in ['neutral_return_frame','revision_start_frame']:
            if key in release:release[key]=frame(release[key])
        for key in ['grasp_motion_targets','grasp_posture_lock','native_tracking_clearance','full_pickup_validation']:
            if key in v:v.setdefault('superseded_timing_bound_specs',[]).append(dict(field=key,evidence=v.pop(key)))
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));bundle['reference_dir']=str(outrefs.resolve())
    bundle.pop('full_pickup_validation',None)
    bundle['pickup_probe']=dict(profiles=[dict(label='retimed_zero_repeat'+str(i),parameters=[0.]*8,ramp=False,playback_rate=1.) for i in range(32)])
    (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    # Persist the same paired visual/collision evidence as spatial proposals.
    # Parent and candidate keep separate clocks and exact reference manifests.
    from .reference_diagnostics import RegisteredModel
    from .stance_lock import audit as motion_audit
    states=a.output/'states';states.mkdir();cases=[];metrics={}
    for label,folder in [('parent',refs),('candidate',outrefs)]:
        spec=next(v for v in json.loads((folder/'manifest.json').read_text())['clips'] if v['clip']==a.clip)
        model=RegisteredModel(folder,spec);times,poses,objects,names=model.load()
        path=states/(a.clip+'_'+label+'.npz')
        np.savez(path,time=times,qpos=poses,object_pose_wxyz=objects,joint_names=np.array(names))
        metrics[label]=motion_audit(model,times,poses,objects,names,True)
        cases.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=path.name,data_sha256=digest(path),reference_dir=str(folder.resolve()),reference_manifest_sha256=digest(folder/'manifest.json'),kinematic_calibration=spec['kinematic_calibration'],termination=['Unqualified source-clock-preserving transport retiming; no policy']))
    (states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence,clips=[dict(clip=a.clip,metrics=metrics)]),indent=2))
    print('POST_ACQUISITION_RETIMED',a.clip,evidence,flush=True)


if __name__=='__main__':main()
