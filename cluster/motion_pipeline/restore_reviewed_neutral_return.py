"""Restore a source-reviewed unloaded upper-body return, with fixed support.

After the annotated complete hand departure, smoothly return waist and arm
joints toward their reviewed initial standing pose. Preserve the acquired
prefix, root, legs, physical/motor fingers, scene, object and source clock.
The interpolation is only a proposal: independent swept geometry and local
clearance refinement must still validate it before native pickup testing.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['assets','worker','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--visual-review',type=Path,required=True)
    p.add_argument('--clip',required=True);a=p.parse_args()
    b=json.loads(a.assets.read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text())
    c=next(c for c in manifest['clips'] if c['clip']==a.clip);prior=json.loads((a.worker/'report.json').read_text());assert prior['complete']
    model=RegisteredModel(refs,c);t,Q,O,names=model.load();source=a.worker/'states'/(a.clip+'_candidate.npz')
    with np.load(source) as z:
        for k,v in [('time',t),('qpos',Q),('object_pose_wxyz',O),('joint_names',names)]:np.testing.assert_array_equal(z[k],v)
    release=c['contact_release_evidence'];assert release['source_video_review'] and release['observed_supported_release']
    review=json.loads(a.visual_review.read_text())
    assert review['clip']==a.clip and review['source_video_review'] and review['observed_unloaded_return_to_initial_standing_pose']
    video,=[Path(v) for v in c['capture_inputs'] if v.endswith('.mov')]
    assert digest(video)==c['capture_inputs'][str(video)]==review['source_video_sha256']
    _,first=release['finger_opening_interval_frames'];last=release['neutral_return_frame'];assert 0<=first<last<len(Q)
    columns=np.array([7+j for j,n in enumerate(names[:29]) if n.startswith('waist_') or (any(n.startswith(s+'_') for s in c['active_hands']) and any(v in n for v in ['shoulder','elbow','wrist']))])
    u=np.clip((t-t[first])/(t[last]-t[first]),0.,1.);u=u**3*(10+u*(-15+6*u));result=Q.copy()
    result[first:,columns]=(1-u[first:,None])*Q[first,columns]+u[first:,None]*Q[0,columns]
    np.testing.assert_array_equal(result[:first+1],Q[:first+1]);np.testing.assert_array_equal(result[:,36:],Q[:,36:])
    fixed=[j for j in range(36) if j not in columns];np.testing.assert_array_equal(result[:,fixed],Q[:,fixed])
    np.testing.assert_array_equal(result[last:,columns],np.tile(Q[0,columns],(len(Q)-last,1)))
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir()
    metrics={};cases=[]
    for label,V in [('parent',Q),('candidate',result)]:
        metrics[label]=audit(model,t,V,O,names,True);f=states/(a.clip+'_'+label+'.npz')
        np.savez(f,time=t,qpos=V,object_pose_wxyz=O,joint_names=np.array(names))
        cases.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=f.name,data_sha256=digest(f),kinematic_calibration=c['kinematic_calibration'],termination=['Unloaded neutral-return proposal; not physical pickup']))
    evidence=dict(method=__doc__,implementation_sha256=digest(Path(__file__)),visual_review=str(a.visual_review.resolve()),visual_review_sha256=digest(a.visual_review),source_worker_report_sha256=digest(a.worker/'report.json'),source_reference_sha256=c['reference_sha256'],departure_frame=first,neutral_return_frame=last,initial_pose_joint_target=True,root_legs_fingers_object_clock_fixed=True,loaded_prefix_bitwise_fixed=True,maximum_upper_joint_change_rad=float(abs(result-Q).max()),fresh_clearance_and_native_required=True)
    new=copy.deepcopy(manifest)
    for v in new['clips']:
        target=outrefs/v['reference']
        if v['clip']!=a.clip:target.symlink_to((refs/v['reference']).resolve());continue
        with np.load(refs/v['reference']) as z:data={k:z[k].copy() for k in z.files}
        data['body_joint_positions']=result[:,7:36];np.savez(target,**data)
        v.update(reference_sha256=digest(target),reviewed_neutral_return=evidence,motion_revision_interval_frames=[first+1,last-1],local_repair_dofs=[names[j-7] for j in columns])
        v['contact_release_evidence']=copy.deepcopy(release);v['contact_release_evidence']['neutral_pose_source']='initial_reviewed_standing_pose'
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());(a.output/'bundle.json').write_text(json.dumps(b,indent=2))
    (states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
    report=dict(complete=True,accepted=False,executable=False,training_gate_passed=False,method=__doc__,comparison_parent='initialization candidate',calibration=c['kinematic_calibration'],initialization=dict(path=str(source.resolve()),sha256=digest(source)),optimization_joint_names=[names[j-7] for j in columns],reviewed_neutral_return=evidence,clips=[dict(clip=a.clip,metrics=metrics)])
    (a.output/'report.json').write_text(json.dumps(report,indent=2));print('REVIEWED_NEUTRAL_RETURN',a.clip,first,last,metrics['candidate']['collision_240hz']['maximum_depth_m'],flush=True)


if __name__=='__main__':main()
