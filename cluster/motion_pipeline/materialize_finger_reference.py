"""Turn a tested reference-timing/opposition hypothesis into attributed data.

Body/object trajectories stay exact. Any tested inactive opposition change is
recorded explicitly rather than silently dropped. Existing six-axis
closure corrections remain separate virtual PD commands. No promotion occurs:
the new physical reference needs geometry, video and fresh native validation.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import audit


def smooth(x):
    x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['probe','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);choice=p.add_mutually_exclusive_group(required=True);choice.add_argument('--profile');choice.add_argument('--case-data')
    a=p.parse_args();raw=json.loads((a.probe/'report.json').read_text());assert raw['complete']
    matches=[c for c in raw['cases'] if c['clip']==a.clip and (c['data']==a.case_data if a.case_data else c['profile']['label']==a.profile)]
    assert len(matches)==1,'Select an exact unique native trial';case=matches[0]
    source=a.probe/case['data'];assert digest(source)==case['data_sha256']
    assert case['profile'].get('playback_rate',1.)==1.,'Retimed hypotheses require explicit clock materialization first'
    assets=Path(raw['assets_path']);assert digest(assets)==raw['assets_sha256'];bundle=json.loads(assets.read_text())
    parent=Path(bundle['reference_dir']);manifest=json.loads((parent/'manifest.json').read_text())
    assert digest(parent/'manifest.json')==raw['reference_manifest_sha256']
    c=next(v for v in manifest['clips'] if v['clip']==a.clip);model=RegisteredModel(parent,c);clock,Q,O,names=model.load()
    assert c['reference_sha256']==case['reference_sha256'];profile=case['profile'];values=profile['parameters']
    advance=profile.get('finger_reference_advance_frames',0);assert int(advance)==advance and 0<=advance<=4
    assert profile.get('diagnostic_preload_scale',0.)==0.,'Independent fourteen-axis preload cannot be materialized as a physical reference'
    assert not (advance and profile.get('velocity_lead_s',0.)),'Unsupported combined lag proposals'
    mask=np.array([any(n.startswith(s+'_') for s in c['active_hands']) for n in names[29:]])
    start=c['contact_interval'][0]/30+profile.get('time_offset_s',0.);duration=profile.get('ramp_duration_s',.65)
    def reference(t):
        out=np.stack([np.interp(t+advance/30 if mask[j] else t,clock,Q[:,36+j]) for j in range(14)],axis=-1)
        blend=smooth((t-(start-duration))/duration) if profile.get('ramp',False) else np.ones_like(t)
        release=c.get('contact_release_evidence')
        if release:
            first,last=np.array(release['finger_opening_interval_frames'])/30
            blend*=1-smooth((t-first)/(last-first))
        out[:,0]+=values[6]*blend;out[:,7]+=values[7]*blend
        return out
    finger=reference(clock);candidate=Q.copy();candidate[:,36:]=finger
    np.testing.assert_array_equal(candidate[:,:36],Q[:,:36])
    inactive_change=float(abs(candidate[:,36:][:,~mask]-Q[:,36:][:,~mask]).max(initial=0.))
    if not any(values[6:]):np.testing.assert_array_equal(candidate[:,36:][:,~mask],Q[:,36:][:,~mask])
    with np.load(source) as z:
        assert 'finger_controller_reference' in z,'Cannot independently reconstruct tested reference'
        expected=reference(z['time']);err=float(abs(expected-z['finger_controller_reference']).max())
        assert err<2e-5,('Tested command reconstruction mismatch',err)
        sampled=np.stack([np.interp(z['time'],clock,finger[:,j]) for j in range(14)],axis=-1)
        interpolation_error=float(abs(sampled-expected).max())
    a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';states=a.output/'states';refs.mkdir();states.mkdir()
    new=copy.deepcopy(manifest);evidence=dict(parent_reference_sha256=c['reference_sha256'],source_probe_report_sha256=digest(a.probe/'report.json'),source_case=case,
        finger_reference_advance_frames=advance,opposition_radians=values[6:],six_axis_virtual_correction_not_baked=values[:6],maximum_tested_reference_reconstruction_error_rad=err,
        materialized_interpolation_difference_rad=interpolation_error,inactive_hand_reference_change_max_rad=inactive_change,inactive_change_reason='Exact reconstruction of the recorded opposition proposal, including an inactive hand when present; no unrecorded change',six_axis_velocity_lead_s_not_baked=profile.get('velocity_lead_s',0.),production_action_law_changed=False,requires_fresh_native_validation=True)
    for meta in new['clips']:
        dst=refs/meta['reference']
        if meta['clip']!=a.clip:dst.symlink_to((parent/meta['reference']).resolve());continue
        with np.load(parent/meta['reference']) as z:data={k:z[k].copy() for k in z.files}
        data['finger_joint_positions']=finger;np.savez(dst,**data);meta.update(reference_sha256=digest(dst),finger_reference_revision=evidence)
        if 'native_tracking_clearance' in meta:
            meta['superseded_tracking_scenario']=dict(reason='Finger reference changed; regenerate from fresh native replay',evidence=meta.pop('native_tracking_clearance'))
    new.update(parent_manifest_sha256=digest(parent/'manifest.json'),status='materialized_finger_candidate_pending_geometry_video_native_validation',training_started=False)
    (refs/'manifest.json').write_text(json.dumps(new,indent=2));metrics={};cases=[]
    for label,q in [('parent',Q),('candidate',candidate)]:
        metrics[label]=audit(model,clock,q,O,names,True);file=states/(a.clip+'_'+label+'.npz');np.savez(file,time=clock,qpos=q,object_pose_wxyz=O,joint_names=np.array(names))
        cases.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=file.name,data_sha256=digest(file),kinematic_calibration=c['kinematic_calibration'],termination=['Unpromoted materialized reference hypothesis']))
    (states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
    result=dict(complete=True,accepted=False,executable=False,training_gate_passed=False,method=__doc__,calibration=c['kinematic_calibration'],reference_metadata=next(v for v in new['clips'] if v['clip']==a.clip),
        evidence=evidence,clips=[dict(clip=a.clip,metrics=metrics)],root_placement_history=c.get('root_placement_history',[]))
    (a.output/'report.json').write_text(json.dumps(result,indent=2));bundle['reference_dir']=str(refs.resolve())
    controls=copy.deepcopy(profile);controls['parameters']=list(values[:6])+[0.,0.];controls['finger_reference_advance_frames']=0;controls['label']='materialized_'+profile['label']
    controls['per_clip']={v['clip']:(controls['parameters'] if v['clip']==a.clip else [0.]*8) for v in new['clips']}
    bundle['pickup_probe']=dict(profiles=[controls],source_report_sha256=digest(a.probe/'report.json'))
    (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2));print('FINGER_REFERENCE_MATERIALIZED',a.clip,err,flush=True)


if __name__=='__main__':main()
