"""Condition a failed arm trajectory with an attributed small coherent XY stance.

Use only after recorded arm-only contact/conditioning failures. Try bounded
waist freedom first, then 1--5 cm toward the loaded hand center if needed.
Refit the same world wrist targets and retain an attributed proposal. The scene, independent object, root
orientation/height, legs, fingers, actuation and clock remain fixed. Both feet
translate coherently with the robot. This is embodiment adaptation, not a
recovered root measurement or an executable-motion certificate.
"""
import argparse,copy,json,subprocess
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest
from .repair_reference_support import wrists
from .retain_acquired_grasp import smooth
from .smooth_loaded_arm_branches import project_smooth_arms,dense_wrist_errors
from .stance_lock import audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['candidate','probe','audit','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True)
    p.add_argument('--arm-attempt',type=Path,action='append',required=True);a=p.parse_args();assert len(a.arm_attempt)>=2
    failures=[]
    for path in a.arm_attempt:
        x=json.loads(path.read_text());assert x['complete'] and x.get('training_gate_passed') is False
        failures.append(dict(path=str(path.resolve()),sha256=digest(path),scope='Unqualified arm-only reconstruction attempt; not a root-placement measurement'))
    raw=json.loads((a.probe/'report.json').read_text());checked=json.loads(a.audit.read_text())
    assert raw['complete'] and checked['task_motion_screen_passed'] and not checked['mechanical_screen_passed']
    case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data]
    assert digest(a.probe/a.case_data)==case['data_sha256']==checked['raw_data_sha256']
    b=json.loads((a.candidate/'bundle.json').read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());c=next(v for v in manifest['clips'] if v['clip']==a.clip)
    assert digest(refs/c['reference'])==c['reference_sha256']==case['reference_sha256']
    with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
    model=RegisteredModel(refs,c);t,Q,O,names=model.load();targets=wrists(model,Q,O,names)
    first=int(np.searchsorted(t,c['retained_native_grasp']['anchor_time_s']));last=int(np.searchsorted(t,c['contact_release_evidence']['finger_opening_interval_frames'][0]/30))
    source_dense=dense_wrist_errors(model,t,Q,O,names,targets,first,last)
    source_acceleration=float(abs(np.diff(np.diff(Q[:,7:36],axis=0)/np.diff(t)[:,None],axis=0)/np.diff(t[:-1])[:,None]).max())
    stamp=source_dense['worst'][0]['time_s'];frame=int(np.argmin(abs(t-stamp)));model.pose(Q[frame],O[frame],names,collisions=False)
    shoulder=np.mean([model.R@model.d.xpos[model.m.body(s+'_shoulder_pitch_link').id]+model.t for s in c['active_hands']],axis=0)
    hand=np.mean([model.R@targets[s][frame][0]+model.t for s in c['active_hands']],axis=0)
    direction=hand-shoulder;direction[2]=0.;assert np.linalg.norm(direction)>.01;direction/=np.linalg.norm(direction)
    with np.load(a.probe/a.case_data) as z:
        native_hand=np.array([any(n.startswith(s+'_hand_') or n in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in c['active_hands']) for n in raw['robot_contact_filter_bodies']])
        unsafe=(np.maximum(0.,-z['native_contact_min_separation'])>np.where(native_hand,.003,.001)[None,:]).any(1)
        first_unsafe=float(z['time'][np.flatnonzero(unsafe)[0]]) if unsafe.any() else None
        hand_columns=[j for j,n in enumerate(raw['robot_contact_filter_bodies']) if any(n.startswith(s+'_hand_') or n in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in c['active_hands'])]
        touch=np.linalg.norm(z['object_robot_force'][:,hand_columns],axis=-1).sum(-1)>.1
        width=max(1,int(round(.05/np.median(np.diff(z['time'])))))
        spans=np.flatnonzero(np.convolve(touch.astype(int),np.ones(width,dtype=int),'valid')==width);assert len(spans)
        first_contact=float(z['time'][spans[0]])
    arrival=max(1,c['contact_interval'][0]-12)
    arrival=min(arrival,max(1,int(np.searchsorted(t,max(1/30,first_contact-.4),side='right')-1)))
    blend=smooth(t/max(float(t[arrival]),1e-6))
    neutral_weight=1-blend+smooth((t-(t[-1]-.75))/.75)
    trials=[];best=None
    # A zero-translation proposal has no reason to rewrite safe acquisition.
    # Start at the retained grasp, extending earlier only for measured faults.
    anchor=float(c['retained_native_grasp']['anchor_time_s'])
    repair_start=anchor if first_unsafe is None or first_unsafe>=anchor else max(0.,first_unsafe-.75)
    retained_first=max(1,int(np.searchsorted(t,repair_start,side='right')))
    sufficient=False
    for amount in [0.,.01,.02,.03,.04,.05]:
        shift=direction*amount;seed=Q.copy();seed[:,:3]+=shift
        goals={s:[(p+neutral_weight[i]*(model.R.T@shift),A) for i,(p,A) in enumerate(values)] for s,values in targets.items()}
        solver_first=retained_first if amount==0. else 1
        for include_waist in [False,True]:
            result,history,columns=project_smooth_arms(model,t,seed,O,names,goals,solver_first,source_width=.5,include_waist=include_waist)
            np.testing.assert_array_equal(result[:solver_first],seed[:solver_first])
            maximum_position=maximum_angle=0.;unwanted=0.
            for i,row in enumerate(result):
                model.pose(row,O[i],names)
                for side,values in goals.items():
                    body=model.m.body(side+'_wrist_yaw_link').id;p0,A0=values[i]
                    maximum_position=max(maximum_position,float(np.linalg.norm(model.d.xpos[body]-p0)))
                    maximum_angle=max(maximum_angle,float(Rotation.from_matrix(A0@model.d.xmat[body].reshape(3,3).T).magnitude()))
                for hit in model.collisions():
                    intended=hit['category']=='object_robot' and any(any(n.startswith(s+'_hand_') or n in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in c['active_hands']) for n in hit['bodies'])
                    if not intended and hit['category']!='object_room' and not (hit['category']=='robot_room' and any('ankle' in n for n in hit['bodies'])):unwanted=max(unwanted,hit['depth_m'])
            dense=dense_wrist_errors(model,t,result,O,names,goals,first,last)
            acceleration=float(abs(np.diff(np.diff(result[:,7:36],axis=0)/np.diff(t)[:,None],axis=0)/np.diff(t[:-1])[:,None]).max())
            eligible=maximum_position<.0001 and maximum_angle<.001 and unwanted<.001
            score=max(dense['maximum_position_error_m']/.0001,dense['maximum_angle_error_rad']/.001,acceleration/80.)
            trial=dict(translation_world_m=shift.tolist(),norm_m=amount,original_body_prefix_preserved_through_s=float(t[solver_first-1]) if amount==0. else None,maximum_frame_wrist_error_m=maximum_position,maximum_frame_wrist_angle_error_rad=maximum_angle,video_frame_unwanted_depth_m=unwanted,dense_wrist_errors=dense,maximum_body_acceleration_rad_s2=acceleration,kinematic_screen_passed=eligible,waist_escalated=include_waist,score=score)
            trials.append(trial);print('REACH_PLACEMENT_TRIAL',amount,'waist',include_waist,maximum_position,unwanted,dense['maximum_position_error_m'],acceleration,flush=True)
            if eligible and (best is None or score<best[0]):best=(score,result,shift,trial,columns)
            # Prefer the lowest hierarchy level that gives a substantial dense
            # improvement without worsening source acceleration. Native replay
            # follows before more speculative stance search; these are proposal
            # stopping criteria, never relaxed pickup/collision gates.
            if eligible and dense['maximum_position_error_m']<min(.0005,.5*source_dense['maximum_position_error_m']) and acceleration<=1.05*source_acceleration:
                sufficient=True;break
        if sufficient:break
    assert best is not None,'No small supported placement passed frame-level wrist/scene screening; no candidate exported'
    _,result,shift,selected,columns=best
    np.testing.assert_allclose(result[:,:3]-Q[:,:3],np.tile(shift,(len(t),1)),atol=1e-12)
    immutable=[j for j in range(3,Q.shape[1]) if j not in columns]
    np.testing.assert_array_equal(result[:,immutable],Q[:,immutable])
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir()
    evidence=dict(method=__doc__,arm_only_failures=failures,source_native_path=str((a.probe/a.case_data).resolve()),source_native_sha256=digest(a.probe/a.case_data),source_audit_sha256=digest(a.audit),source_reference_sha256=c['reference_sha256'],
                  root_translation_world_m=shift.tolist(),maximum_translation_m=.05,direction_world=direction.tolist(),conditioning_source_time_s=stamp,source_dense_wrist_errors=source_dense,source_body_acceleration_rad_s2=source_acceleration,trials=trials,selected=selected,
                  first_source_native_limit_violation_s=first_unsafe,retained_grasp_anchor_time_s=anchor,first_measured_hand_contact_s=first_contact,neutral_wrist_translation_faded_by_s=float(t[arrival]),final_neutral_translation_fade_s=.75,neutral_start_and_end_follow_coherent_robot_placement=True,root_height_orientation_and_legs_fixed=True,physical_fingers_motor_scene_object_camera_and_clock_fixed=True,source_arm_bound_rad=.5,waist_bound_rad=.04,scene_and_object_not_translated=True,
                  requires_full_native_and_visual_revalidation=True,generator_sha256=digest(Path(__file__)),generator_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    new=copy.deepcopy(manifest)
    for clip in new['clips']:
        path=outrefs/clip['reference']
        if clip['clip']!=a.clip:path.symlink_to((refs/clip['reference']).resolve());continue
        data.update(root_pose_wxyz=result[:,:7],body_joint_positions=result[:,7:36]);np.savez(path,**data)
        clip.update(reference_sha256=digest(path),conditioning_placement=evidence,root_initial_displacement_world_m=(np.array(clip.get('root_initial_displacement_world_m',[0.,0.,0.]))+shift).tolist(),root_placement_history=[*clip.get('root_placement_history',[]),evidence])
        if 'native_tracking_clearance' in clip:clip['superseded_conditioning_tracking_scenario']=clip.pop('native_tracking_clearance')
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());b.pop('full_pickup_validation',None)
    b['pickup_probe']=dict(profiles=[dict(label='conditioned_placement_zero_repeat'+str(i),parameters=[0.]*8,ramp=False,playback_rate=1.) for i in range(32)])
    (a.output/'bundle.json').write_text(json.dumps(b,indent=2));metrics={};cases=[]
    for label,values in [('parent',Q),('candidate',result)]:
        path=states/(a.clip+'_'+label+'.npz');np.savez(path,time=t,qpos=values,object_pose_wxyz=O,joint_names=np.array(names));metrics[label]=audit(model,t,values,O,names,True);paired=refs if label=='parent' else outrefs
        cases.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=path.name,data_sha256=digest(path),reference_dir=str(paired.resolve()),reference_manifest_sha256=digest(paired/'manifest.json'),kinematic_calibration=c['kinematic_calibration'],termination=['Unqualified conditional XY placement; no policy']))
    (states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence,clips=[dict(clip=a.clip,metrics=metrics)]),indent=2))
    print('CONDITIONED_REACH_PLACEMENT_READY',a.clip,shift.tolist(),selected['dense_wrist_errors']['maximum_position_error_m'],flush=True)


if __name__=='__main__':main()
