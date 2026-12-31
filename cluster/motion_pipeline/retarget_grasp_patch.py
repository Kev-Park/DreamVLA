"""Move a trapped grasp to a nearby clear object-relative contact patch.

Search small rigid-hand translations using an attributed contacting native pose.
Require clearance of the entire hand and proximity of the measured loaded
digits. Fit that displacement before first contact, retain it during carry,
and return only after the source hand clears the object. Keep the scene,
independent object track, fingers, motor law, support and video clock fixed.
Geometry sampling is not a grasp certificate: full native pickup and the
parent/candidate visual/collision/continuity checks remain mandatory.
"""
import argparse,copy,json,subprocess
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest
from .repair_reference_support import wrists
from .retain_acquired_grasp import smooth
from .stance_lock import audit


def main(mode='reacquisition'):
    assert mode in ('reacquisition','carry_relief','contact_pivot','contact_pivot_acquisition','contact_event','earliest_patch')
    event_mode=mode=='contact_event'
    first_patch=event_mode or mode=='earliest_patch'
    pivot_mode=mode.startswith('contact_pivot')
    preserve_acquisition=mode in ('carry_relief','contact_pivot')
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['candidate','probe','audit','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True);a=p.parse_args()
    raw=json.loads((a.probe/'report.json').read_text());checked=json.loads(a.audit.read_text())
    assert raw['complete'] and checked['complete'] and checked['task_motion_screen_passed']
    assert digest(a.probe/'report.json')==checked['raw_report_sha256']
    case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data]
    trace=a.probe/case['data'];assert digest(trace)==case['data_sha256']==checked['raw_data_sha256']
    b=json.loads((a.candidate/'bundle.json').read_text());refs=Path(b['reference_dir'])
    manifest=json.loads((refs/'manifest.json').read_text());c=next(v for v in manifest['clips'] if v['clip']==a.clip)
    assert c['reference_sha256']==case['reference_sha256']==digest(refs/c['reference'])
    with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
    model=RegisteredModel(refs,c);clock,Q,O,names=model.load();body_names=raw['robot_contact_filter_bodies']
    with np.load(a.audit.parent/'support_contact_masks.npz') as z:
        stamps=z['time'].copy();carry=z['unsupported_carry']&~z['actual_support']&z['required_hand_contact']
    with np.load(trace) as z:
        np.testing.assert_array_equal(stamps,z['time']);observed_q=z['qpos'].copy();observed_o=z['object_pose_wxyz'].copy()
        depth=np.maximum(0.,-z['native_contact_min_separation']);forces=np.linalg.norm(z['object_robot_force'],axis=-1)
    hand=np.array([any(n.startswith(s+'_hand_') for s in c['active_hands']) for n in body_names])
    opening=c['contact_release_evidence']['finger_opening_interval_frames'][0]
    # A rail can also trap a digit while closing on a supported object. Repair
    # the contacting patch before acquisition instead of ignoring that prefix.
    before_release=stamps<clock[opening]
    if preserve_acquisition:before_release &= carry
    ranked=np.where(before_release[:,None]&hand[None],depth,0.);frame,column=np.unravel_index(ranked.argmax(),ranked.shape)
    event_first=event_last=None
    if first_patch:
        from .prepare_measured_flexion_offsets import earliest_fault
        chain_depth={}
        for j,name in enumerate(body_names):
            if not hand[j]:continue
            chain=name.rsplit('_',2)[0]
            chain_depth[chain]=np.maximum(chain_depth.get(chain,np.zeros(len(stamps))),ranked[:,j])
        chain,event_first,event_last=earliest_fault(chain_depth,stamps)
        event_columns=[j for j,n in enumerate(body_names) if n.startswith(chain+'_')]
        event_rank=np.where(((stamps>=event_first)&(stamps<=event_last))[:,None],ranked[:,event_columns],0.)
        frame,local=np.unravel_index(event_rank.argmax(),event_rank.shape);column=event_columns[local]
    assert ranked[frame,column]>.003;side=body_names[column].split('_hand_')[0]
    q,obj=observed_q[frame],observed_o[frame];basis=Rotation.from_quat(obj[[4,5,6,3]]).as_matrix()
    loaded={}
    window=slice(max(0,frame-10),min(len(stamps),frame+11))
    for digit in ['thumb','index','middle']:
        ids=[j for j,n in enumerate(body_names) if n.startswith(side+'_hand_'+digit+'_')]
        loaded[digit]=float(np.median(forces[window,ids].sum(-1)))
    required=[d for d,f in loaded.items() if f>max(.1,.1*max(loaded.values()))];assert required
    geoms=np.unique(np.concatenate(list(model.hands[side].values())))
    model.pose(q,obj,names,collisions=False)
    original_hit=model.gaps(geoms,distance_limit=1.)
    original_gap=original_hit['gap_m']
    # A small carry repair retains acquired contact. Request a measured
    # clearance improvement, rather than a new wholly separated grasp patch.
    # The SDK/geometry difference is a forecast only, never a certificate.
    desired_gap=original_gap+max(0.,float(ranked[frame,column])-.0025) if mode!='reacquisition' else .0001
    if mode=='earliest_patch':desired_gap=max(.0001,desired_gap)
    grid=np.arange(-.004,.0041,.001) if mode=='carry_relief' or first_patch else np.arange(-.03,.0301,.005)
    samples=[];feasible=[]
    if pivot_mode:
        from .contact_pivot_patch import forward_points,inverse_object_query
        contact_geoms=[g for g in geoms if model.m.body(model.m.geom_bodyid[g]).name==body_names[column]]
        hit=model.gaps(contact_geoms,distance_limit=1.);assert hit['pair'] is not None
        witness=np.asarray(hit['witness_world']);pivot=witness.mean(0)
        normal=witness[0]-witness[1]
        if abs(hit['gap_m'])>1e-9:normal/=hit['gap_m']
        normal/=np.linalg.norm(normal)
        # Check the separating sign through the actual distance query; an
        # object's global center does not define the outside of a hollow rim.
        test=obj.copy();test[:3]-=.0001*normal;model.pose(q,test,names,collisions=False)
        if model.gaps(contact_geoms,distance_limit=1.)['gap_m']<hit['gap_m']:normal=-normal
        model.pose(q,obj,names,collisions=False)
        vertices=np.concatenate([model.vertices(g) for g in geoms])
        for rx in [-6.,-3.,0.,3.,6.]:
          for ry in [-6.,-3.,0.,3.,6.]:
           for rz in [-6.,-3.,0.,3.,6.]:
            rotvec=np.deg2rad([rx,ry,rz])
            if np.linalg.norm(rotvec)>np.deg2rad(8.):continue
            for distance in [0.,.001,.002]:
                shift=basis.T@normal*distance
                query=inverse_object_query(obj,pivot,basis,rotvec,shift);model.pose(q,query,names,collisions=False)
                gap=model.gaps(geoms,distance_limit=1.)['gap_m']
                digit_gaps={d:model.gaps(model.hands[side][d],distance_limit=1.)['gap_m'] for d in required}
                displacement=float(np.linalg.norm(forward_points(vertices,pivot,basis,rotvec,shift)-vertices,axis=1).max())
                row=dict(shift_object_axes_m=shift.tolist(),rotation_object_axes_rotvec_rad=rotvec.tolist(),pivot_object_axes_m=(basis.T@(pivot-obj[:3])).tolist(),norm_m=displacement,minimum_hand_gap_m=gap,required_digit_gaps_m=digit_gaps)
                samples.append(row)
                if gap>=desired_gap and all(v<=.003 for v in digit_gaps.values()):feasible.append(row)
    else:
     for x in grid:
      for y in grid:
       for z in grid:
        shift=np.array([x,y,z]);norm=float(np.linalg.norm(shift))
        if norm>(.004 if mode=='carry_relief' or first_patch else .04):continue
        # Translating only the query object oppositely is exactly equivalent
        # for hand/object distances. No candidate object is moved or saved.
        query=obj.copy();query[:3]-=basis@shift;model.pose(q,query,names,collisions=False)
        gap=model.gaps(geoms,distance_limit=1.)['gap_m']
        digit_gaps={d:model.gaps(model.hands[side][d],distance_limit=1.)['gap_m'] for d in required}
        row=dict(shift_object_axes_m=shift.tolist(),norm_m=norm,minimum_hand_gap_m=gap,required_digit_gaps_m=digit_gaps)
        samples.append(row)
        if gap>=desired_gap and all(v<=.003 for v in digit_gaps.values()):feasible.append(row)
    assert feasible,'No nearby clear patch retains measured digit contact; a different grasp topology is required'
    selected=min(feasible,key=lambda v:(v['norm_m'],-v['minimum_hand_gap_m']))
    shift=np.array(selected['shift_object_axes_m'])
    touch=forces[:,[j for j,n in enumerate(body_names) if n.startswith(side+'_hand_')]].sum(-1)>.1
    width=max(1,int(round(.05/np.median(np.diff(stamps)))))
    runs=np.flatnonzero(np.convolve(touch.astype(int),np.ones(width,dtype=int),'valid')==width);assert len(runs)
    first_contact=float(stamps[runs[0]]);full=max(.1,first_contact-.1);begin=max(0.,full-.8)
    if preserve_acquisition:
        unsafe=before_release&(depth[:,column]>.003)
        assert unsafe.any()
        full=float(stamps[np.flatnonzero(unsafe)[0]])
        begin=max(float(c['retained_native_grasp']['anchor_time_s']),full-.5)
        assert full>begin,'The retained grasp has no clean interval for local carry relief'
    neutral=min(len(clock)-1,c['contact_release_evidence']['neutral_return_frame'])
    clear=None
    for i in range(opening+1,neutral):
        observed=int(np.argmin(abs(stamps-clock[i])))
        model.pose(observed_q[observed],observed_o[observed],names,collisions=False)
        side_columns=[j for j,n in enumerate(body_names) if n.startswith(side+'_hand_') or n in [side+'_wrist_yaw_link',side+'_rubber_hand']]
        no_native_contact=forces[observed,side_columns].sum()<.1
        if no_native_contact and model.gaps(geoms,distance_limit=1.)['gap_m']>selected['norm_m']+.015:
            clear=i;break
    assert clear is not None,'No source hand-clear return point'
    end=min(clock[neutral],clock[clear]+.5);assert end>clock[clear]
    if event_mode:
        # A short pulse returns before subsequent acquisition/carry instead of
        # relocating the grasp for the entire task. This return is a hypothesis,
        # not the measured whole-hand-clear release used by other modes.
        full=max(.05,event_first-.05);begin=max(0.,full-.45)
        clear=min(len(clock)-2,int(np.searchsorted(clock,event_last+.1)))
        end=min(float(clock[-1]),event_last+.5);assert end>clock[clear]>full
    weight=smooth((clock-begin)/(full-begin))*(1-smooth((clock-clock[clear])/(end-clock[clear])))
    targets=wrists(model,Q,O,names);axes=Rotation.from_quat(O[:,[4,5,6,3]]).as_matrix()
    for i,(position,rotation) in enumerate(targets[side]):
        if pivot_mode:
            pivot_world=O[i,:3]+axes[i]@np.array(selected['pivot_object_axes_m'])
            rotvec=np.array(selected['rotation_object_axes_rotvec_rad'])
            world_position=model.R@position+model.t
            updated=forward_points(world_position,pivot_world,axes[i],rotvec,shift,weight[i])
            delta=axes[i]@Rotation.from_rotvec(weight[i]*rotvec).as_matrix()@axes[i].T
            targets[side][i]=(model.R.T@(updated-model.t),model.R.T@delta@model.R@rotation)
        else:targets[side][i]=(position+model.R.T@(axes[i]@shift)*weight[i],rotation)
    editable=np.flatnonzero(weight>0);assert len(editable)

    def fit(expanded=False,root_shift=None):
        root_shift=np.zeros(3) if root_shift is None else np.asarray(root_shift)
        position_scale,angle_scale=(10000.,1000.) if mode=='earliest_patch' else (1000.,100.)
        columns=np.array([7+j for j,n in enumerate(names[:29]) if
            ((n.startswith(side+'_') or expanded and any(n.startswith(s+'_') for s in c['active_hands'])) and any(v in n for v in ['shoulder','elbow','wrist'])) or (expanded and n.startswith('waist_'))])
        joints=np.array([model.m.joint(names[j-7]).id for j in columns]);dofs=model.m.jnt_dofadr[joints]
        joint_bounds=model.m.jnt_range[joints];widths=np.array([.04 if names[j-7].startswith('waist_') else .3 for j in columns])
        regularization=np.array([2. if names[j-7].startswith('waist_') else .02 for j in columns])
        result=Q.copy();result[:,:3]+=root_shift;max_position=max_angle=0.
        for i in editable:
            prior=Q[i,columns];lo=np.maximum(joint_bounds[:,0]+1e-8,prior-widths);hi=np.minimum(joint_bounds[:,1]-1e-8,prior+widths)
            lo=np.maximum(lo,result[i-1,columns]-7.2/30);hi=np.minimum(hi,result[i-1,columns]+7.2/30);assert (lo<hi).all()
            def value(v,jacobian=False):
                pose=Q[i].copy();pose[:3]+=root_shift;pose[columns]=v;model.pose(pose,O[i],names,collisions=False);rows=[]
                for s in (c['active_hands'] if expanded else [side]):
                    body=model.m.body(s+'_wrist_yaw_link').id;position,rotation=targets[s][i]
                    position=position+(model.R.T@root_shift)*(1-weight[i])
                    if jacobian:
                        P,A=np.zeros((2,3,model.m.nv));mj.mj_jacBody(model.m,model.d,P,A,body)
                        rows.extend([position_scale*P[:,dofs],-angle_scale*A[:,dofs]])
                    else:rows.extend([position_scale*(model.d.xpos[body]-position),angle_scale*Rotation.from_matrix(rotation@model.d.xmat[body].reshape(3,3).T).as_rotvec()])
                rows.append(np.diag(regularization) if jacobian else regularization*(v-prior))
                return np.vstack(rows) if jacobian else np.concatenate(rows)
            # At a source joint limit, the feasible temporal interval can be
            # narrower than a fixed inward epsilon. SciPy safely makes its own
            # strictly feasible adjustment from an exact bounded endpoint.
            solved=least_squares(value,np.clip(prior,lo,hi),jac=lambda v:value(v,True),bounds=(lo,hi),max_nfev=70,ftol=1e-11,xtol=1e-11,gtol=1e-11)
            result[i,columns]=solved.x;value(solved.x)
            for s in (c['active_hands'] if expanded else [side]):
                body=model.m.body(s+'_wrist_yaw_link').id;position,rotation=targets[s][i]
                position=position+(model.R.T@root_shift)*(1-weight[i])
                max_position=max(max_position,float(np.linalg.norm(model.d.xpos[body]-position)))
                max_angle=max(max_angle,float(Rotation.from_matrix(rotation@model.d.xmat[body].reshape(3,3).T).magnitude()))
        return result,max_position,max_angle
    result,position_error,angle_error=fit();arm_only_error=position_error;expanded=False
    position_tolerance=.0001 if mode=='earliest_patch' else .001
    if position_error>position_tolerance or (mode=='earliest_patch' and angle_error>.001):
        alternate,e,aerr=fit(True)
        if max(e/position_tolerance,aerr/.001)<max(position_error/position_tolerance,angle_error/.001):result,position_error,angle_error,expanded=alternate,e,aerr,True
    root_shift=np.zeros(3);stance_trials=[]
    if mode=='earliest_patch' and (position_error>position_tolerance or angle_error>.001):
        # Only after arm and bounded-waist failure, use the actual FK residual
        # to propose a tiny coherent horizontal stance adaptation. The scene,
        # object and task wrist targets stay fixed; neutral wrists follow the
        # robot outside contact. Feet translate together with unchanged legs.
        residuals=[]
        for i in editable:
            model.pose(result[i],O[i],names,collisions=False)
            for s in c['active_hands']:
                body=model.m.body(s+'_wrist_yaw_link').id
                residuals.append((float(np.linalg.norm(targets[s][i][0]-model.d.xpos[body])),model.R@(targets[s][i][0]-model.d.xpos[body])))
        _,direction=max(residuals,key=lambda v:v[0]);direction[2]=0.
        if np.linalg.norm(direction)>1e-6:
            direction/=np.linalg.norm(direction)
            for amount in [.001,-.001,.002,-.002,.004,-.004]:
                shift=amount*direction;candidate,e,aerr=fit(True,shift)
                stance_trials.append(dict(root_translation_world_m=shift.tolist(),maximum_wrist_error_m=e,maximum_wrist_angle_error_rad=aerr))
                print('PATCH_STANCE_TRIAL',amount,e,aerr,flush=True)
                if max(e/position_tolerance,aerr/.001)<max(position_error/position_tolerance,angle_error/.001):result,position_error,angle_error,expanded,root_shift=candidate,e,aerr,True,shift
                if position_error<position_tolerance and angle_error<.001:break
    np.testing.assert_allclose(result[:,:3]-Q[:,:3],np.tile(root_shift,(len(Q),1)),atol=1e-12)
    np.testing.assert_array_equal(result[:,3:19],Q[:,3:19]);np.testing.assert_array_equal(result[:,36:],Q[:,36:])
    neutral=Q[weight==0].copy();neutral[:,:3]+=root_shift
    np.testing.assert_array_equal(result[weight==0],neutral)
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir()
    evidence=dict(method=__doc__,source_case_sha256=digest(trace),source_audit_sha256=digest(a.audit),source_reference_sha256=c['reference_sha256'],side=side,measured_source_time_s=float(stamps[frame]),measured_source_sdk_depth_m=float(ranked[frame,column]),required_digits=required,measured_digit_loads_N=loaded,geometry_only_search=True,search_samples=len(samples),feasible_samples=len(feasible),selected=selected,other_feasible=sorted(feasible,key=lambda v:v['norm_m'])[:20],query_object_translation_is_not_a_candidate_object_change=True,offset_rise_interval_s=[begin,full],first_measured_contact_s=first_contact,return_interval_s=[float(clock[clear]),float(end)],maximum_wrist_target_error_m=position_error,maximum_wrist_target_angle_error_rad=angle_error,arm_only_wrist_error_m=arm_only_error,waist_escalation=expanded,root_legs_fingers_motor_object_scene_and_video_clock_unchanged=True,fresh_native_required=True)
    evidence['return_gate']='Measured whole-hand clearance and native contact force below 0.1 N; reference finger poses are not taken as release truth'
    evidence['source_contact_selection_scope']='Deepest digit/object SDK contact before release, including acquisition; source full-task audit passed, but no qualification is inherited'
    evidence.update(mode=mode,original_measured_geometry_gap_m=original_gap,desired_measured_geometry_gap_m=desired_gap,clearance_forecast_is_not_native_evidence=True)
    evidence.update(root_translation_world_m=root_shift.tolist(),root_placement_after_arm_and_waist_failure=bool(np.linalg.norm(root_shift)),stance_trials=stance_trials,maximum_stance_translation_m=.004,root_height_orientation_and_legs_fixed=True)
    evidence['root_legs_fingers_motor_object_scene_and_video_clock_unchanged']=not bool(np.linalg.norm(root_shift))
    if mode=='carry_relief':
        evidence['method']='Millimeter-scale object-relative wrist correction after a verified acquired grasp, initialized by measured contact geometry. Finger poses/drives, approach, root, legs, object and clock remain fixed. Full native replay is mandatory.'
        evidence['source_contact_selection_scope']='Deepest measured unsupported-carry SDK contact; preserve the successful acquisition exactly through the retained anchor'
    if event_mode:
        evidence.update(method='Bounded whole-hand spatial pulse around the earliest native digit contact event. Restore the original wrist path after that event; all finger targets and motor references remain fixed. Full fresh native validation is required.',
                        first_contact_event_s=[event_first,event_last],return_gate='Short event-local return hypothesis; no clearance certificate inherited',
                        source_contact_selection_scope='Earliest violating digit, deepest witness within its first temporal cluster',
                        motor_finger_object_and_clock_unchanged=True)
    if mode=='earliest_patch':
        evidence.update(method='Acquire a nearby clear patch selected from the earliest native digit fault. Retain the patch until measured whole-hand clearance in the source trace; never return into ongoing closure. All motor references and independent object evidence stay fixed, with full new native validation required.',
                        first_contact_event_s=[event_first,event_last],
                        source_contact_selection_scope='Earliest violating digit and first temporal cluster',
                        minimum_measured_patch_gap_m=.0001,maximum_patch_displacement_m=.004,
                        source_clear_return_is_a_proposal_not_a_new_native_certificate=True)
    if pivot_mode:
        evidence['method']='Object-relative hand rotation about a measured contact pivot with at most 2 mm normal relief. Fingers/drives and independent object remain fixed. The measured contact is an initializer, not an attachment or a force certificate.'
        evidence['source_contact_selection_scope']='Deepest unsupported-carry digit SDK contact; preserve acquired approach' if preserve_acquisition else 'Deepest pre-release digit SDK contact including acquisition; establish the revised hand patch before contact'
    evidence.update(source_native_path=str(trace.resolve()),source_native_report_path=str((a.probe/'report.json').resolve()),source_native_report_sha256=digest(a.probe/'report.json'),source_audit_path=str(a.audit.resolve()),source_candidate_bundle_path=str((a.candidate/'bundle.json').resolve()),source_candidate_bundle_sha256=digest(a.candidate/'bundle.json'),generator_sha256=digest(Path(__file__)),generator_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    new=copy.deepcopy(manifest)
    for v in new['clips']:
        path=outrefs/v['reference']
        if v['clip']!=a.clip:path.symlink_to((refs/v['reference']).resolve());continue
        data['root_pose_wxyz']=result[:,:7];data['body_joint_positions']=result[:,7:36];np.savez(path,**data)
        v.update(reference_sha256=digest(path),grasp_patch_retarget=evidence)
        if np.linalg.norm(root_shift):
            v['root_initial_displacement_world_m']=(np.array(v.get('root_initial_displacement_world_m',[0.,0.,0.]))+root_shift).tolist()
            v['root_placement_history']=[*v.get('root_placement_history',[]),dict(root_translation_world_m=root_shift.tolist(),reason='Arm and bounded-waist grasp-patch IK did not meet wrist accuracy',stance_trials=stance_trials)]
        if 'native_tracking_clearance' in v:v['superseded_patch_tracking_scenario']=v.pop('native_tracking_clearance')
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());b.pop('full_pickup_validation',None)
    b['pickup_probe']=dict(profiles=[dict(label='patch_shift_zero_repeat'+str(i),parameters=[0.]*8,ramp=False,playback_rate=1.) for i in range(32)])
    (a.output/'bundle.json').write_text(json.dumps(b,indent=2));metrics={};cases=[]
    for label,values in [('parent',Q),('candidate',result)]:
        path=states/(a.clip+'_'+label+'.npz');np.savez(path,time=clock,qpos=values,object_pose_wxyz=O,joint_names=np.array(names))
        metrics[label]=audit(model,clock,values,O,names,True);paired=refs if label=='parent' else outrefs
        cases.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=path.name,data_sha256=digest(path),reference_dir=str(paired.resolve()),reference_manifest_sha256=digest(paired/'manifest.json'),kinematic_calibration=c['kinematic_calibration'],termination=['Unqualified contact-patch retarget; no policy']))
    (states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence,kinematic_target_screen_passed=position_error<.001 and angle_error<.01,clips=[dict(clip=a.clip,metrics=metrics)]),indent=2))
    print('GRASP_PATCH_RETARGET',a.clip,side,selected,'IK',position_error,flush=True)


if __name__=='__main__':main()
