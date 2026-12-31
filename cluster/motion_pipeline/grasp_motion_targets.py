"""Dense retargeting priors plus an attributed object-relative grip hypothesis.

Produces targets and initialization only. Physical reference and virtual PD
commands remain distinct. Object trajectory, source clock and support are fixed.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from .reference_diagnostics import RegisteredModel,digest
from .grasp_approach import open_preshape,project_workspace,project_release
from .stance_lock import audit


def smooth(x):x=np.clip(x,0,1);return x*x*x*(10+x*(-15+6*x))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['references','output']:p.add_argument('--'+key,type=Path,required=True)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--search',type=Path)
    source.add_argument('--geometric-grip',type=Path,help='Explicitly unqualified pose/command initialization; never inherits a retention result')
    p.add_argument('--clip',type=int,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((a.references/'manifest.json').read_text());clip=next(c for c in manifest['clips'] if c['clip']==f'clip{a.clip:02}');model=RegisteredModel(a.references,clip);clock,Q,objects,names=model.load()
    if a.geometric_grip:
        from .grip_initialization import read
        report,case,held,held_object,finger_physical,finger_command=read(a.geometric_grip,names,clip['clip'])
        if report.get('measured_loaded_contact_reference'):
            clip=copy.deepcopy(clip);clip['measured_loaded_contact_reference']=report['measured_loaded_contact_reference'];model.clip=clip
        source_report=a.geometric_grip;native=Path(case['data'])
    else:
        source_report=a.search/'report.json';report=json.loads(source_report.read_text());assert report['complete'];case=next(c for c in report['cases'] if c['clip']==clip['clip'])
        assert not report.get('prescribed_body_constraint_diagnostic'),'Artificial body-lock diagnostic is not a qualified motion seed'
    if not a.geometric_grip and not case.get('geometry',{}).get('valid',True):
        # A failed isolated fixture body/IK proposal is not a valid pose seed.
        # Its independently measured grip may still seed new retargeting, just
        # as an unrelated donor hip collision does not invalidate hand contact.
        measured=case.get('measured_grip_geometry',{})
        assert measured.get('valid') and measured['source_case_sha256']==case['data_sha256'] and case['retained_fraction']>=.95
    if not a.geometric_grip:
        native=a.search/case['data'];assert digest(native)==case['data_sha256']
        case=dict(case,data=str(native.resolve()))
        with np.load(native) as z:
            held=z['qpos'][-1].copy();held_object=z['object_pose_wxyz'][-1].copy();finger_physical=np.median(z['qpos'][-10:,36:],axis=0);finger_command=z['finger_target'].copy()
            np.testing.assert_array_equal(z['joint_names'],np.array(names))
    rawpath,=[Path(k) for k in clip['capture_inputs'] if k.endswith('/dreamcontrol_motion.npz')];assert digest(rawpath)==clip['capture_inputs'][str(rawpath)]
    with np.load(rawpath) as z:
        raw=z['qpos'].copy();rawnames=z['joint_names'][1:].tolist();raw_fps=float(z['fps'])
    with np.load(a.references/clip['reference']) as z:
        source_clock=z['source_video_time_s'].copy() if 'source_video_time_s' in z else None
        if a.geometric_grip and 'finger_physical_joint_positions' in z:
            physical_prior=z['finger_physical_joint_positions'].copy()
            assert physical_prior.shape==Q[:,36:].shape and np.isfinite(physical_prior).all()
            Q[:,36:]=physical_prior
    if source_clock is not None:
        assert source_clock.shape==clock.shape and np.isfinite(source_clock).all() and (np.diff(source_clock)>=0.).all()
        original_clock=np.arange(len(raw))/raw_fps
        assert source_clock.min()>=-1.e-6 and source_clock.max()<=original_clock[-1]+1.e-6
        sample=np.clip(source_clock,0.,original_clock[-1]);aligned=np.column_stack([np.interp(sample,original_clock,raw[:,j]) for j in range(raw.shape[1])])
        aligned[:,3:7]=Slerp(original_clock,Rotation.from_quat(raw[:,[4,5,6,3]]))(sample).as_quat()[:,[3,0,1,2]]
        raw=aligned
    assert len(raw)==len(Q),'A changed source clock requires an explicit source_video_time_s map'
    R=np.array(clip['robot_transform']['rotation']);t=np.array(clip['robot_transform']['translation'])
    rawworld=np.c_[raw[:,:3]@R.T+t,(Rotation.from_matrix(R)*Rotation.from_quat(raw[:,[4,5,6,3]])).as_quat()[:,[3,0,1,2]],raw[:,[7+rawnames.index(n) for n in names]]]
    model.pose(held,held_object,names,collisions=False);relative={};O=Rotation.from_quat(held_object[[4,5,6,3]]).as_matrix()
    for side in clip['active_hands']:
        b=model.m.body(side+'_wrist_yaw_link').id;pw=model.R@model.d.xpos[b]+model.t;Bw=model.R@model.d.xmat[b].reshape(3,3)
        relative[side]=(O.T@(pw-held_object[:3]),O.T@Bw)
    start,end=clip['contact_interval'];annotated_start=start
    release=copy.deepcopy(clip.get('contact_release_evidence'))
    if release:
        opening_start,departure=release['finger_opening_interval_frames'];returned=release['neutral_return_frame']
        assert 0<=opening_start<departure<returned<len(Q)
        if departure!=end:
            # Older exported seeds retained the source contact endpoint while
            # recording a later, actuator-feasible departure. Accept only that
            # explicitly attributed adaptation, never an unexplained mismatch.
            adaptation=release.get('g1_timing_adaptation',{})
            assert adaptation.get('source_annotation',{}).get('departure_frame')==end
        assert release['source_video_review'] and release['observed_supported_release']
        source_timing=dict(opening_start_frame=opening_start,departure_frame=departure,neutral_return_frame=returned)
    neutral=Q.copy()
    if release:
        # Restore the dense source-retargeted arm after contact ends. A previous
        # grasp-fitted endpoint can itself be contaminated by an overlong hold.
        for side in clip['active_hands']:
            cols=[7+j for j,n in enumerate(names) if n.startswith(side+'_') and any(k in n for k in ['shoulder','elbow','wrist'])]
            neutral[:,cols]=Q[0,cols] if release.get('neutral_pose_source')=='initial_reviewed_standing_pose' else rawworld[:,cols]
        if release.get('neutral_pose_source')=='initial_reviewed_standing_pose':
            cols=[7+j for j,n in enumerate(names) if n.startswith('waist_')];neutral[:,cols]=Q[0,cols]
    # Acquire before the independent object track begins its visible transport,
    # rather than using a late proximity interval as the closing trigger.
    rest=np.median(objects[:min(15,len(objects)),:3],axis=0)
    moving=np.flatnonzero(np.linalg.norm(objects[:,:3]-rest,axis=1)>.008)
    if len(moving):
        if report.get('observed_acquisition_path'):
            # Historical proximity annotations can precede the real lift by
            # seconds. A new measured closure should finish at the supported
            # dwell's end, not be forced into that obsolete early interval.
            timing=clip.get('supported_acquisition_retiming')
            start=int(moving[0])
            if timing:
                endpoint=timing.get('dwell_motion_interval_s',[0.,timing['anchor_time_s']+.2+timing['dwell_seconds']])[1]
                start=min(start,int(round(endpoint*30)))
        else:start=min(start,int(moving[0]))
    apertures={};opening_audits={};grip_offsets={};per_hand_held={};approach_directions={};observed_paths={}
    for side in clip['active_hands']:
        if report.get('observed_acquisition_path'):
            from .observed_acquisition_path import plan
            path,cols,evidence=plan(held_object,names,side,report['observed_acquisition_path'])
            observed_paths[side]=(path,cols,evidence)
            aperture=held[36:].copy();aperture[cols]=path[0,6:]
            probe=held.copy();probe[:3]+=path[0,:3];probe[36:]=aperture
            apertures[side]=aperture;per_hand_held[side]=probe;grip_offsets[side]=path[0,:3].tolist();approach_directions[side]=None
            opening_audits[side]=dict(method='Observed OPEN initialization; full prefix was not qualified',source_full_acquisition_screen_failed=report['source_full_acquisition_screen_failed'],path=evidence)
            continue
        model.pose(held,held_object,names,collisions=False);b=model.m.body(side+'_wrist_yaw_link').id
        outward=model.R@(model.d.xpos[b]-model.d.xipos[model.obj]);outward/=np.linalg.norm(outward)
        # Find a clear open insertion pose separately from the closed grip.
        # An approach offset must not displace the load-bearing grasp throughout
        # the carry or contradict its object-relative contact-patch targets.
        attempts=[]
        for distance in [0.,.003,.006,.009,.012,.015]:
            probe=held.copy();probe[:3]+=distance*outward
            aperture,check=open_preshape(model,probe,held_object,names,side)
            attempts.append(dict(direction='radial',offset_m=distance,**check))
            if check['feasible']:break
        chosen_direction=outward;preferred=None
        if not check['feasible']:
            # Try insertion from above for a hook that cannot enter radially.
            # Original radial solutions and their validation remain unchanged.
            directions=[outward+np.array([0.,0.,1.]),np.array([0.,0.,1.])]
            directions=[v/np.linalg.norm(v) for v in directions if np.linalg.norm(v)>1.e-8]
            found=None
            for distance in [0.,.015,.03,.045,.06]:
                for candidate_direction in directions:
                    probe=held.copy();probe[:3]+=distance*candidate_direction
                    aperture,check=open_preshape(model,probe,held_object,names,side,direction=candidate_direction)
                    attempts.append(dict(direction='upward_or_diagonal',offset_m=distance,**check))
                    if check['feasible']:
                        found=(probe,aperture,check,distance,candidate_direction);break
                if found:break
            if found:
                probe,aperture,check,distance,chosen_direction=found;preferred=chosen_direction
        check['approach_search']=attempts
        apertures[side]=aperture;opening_audits[side]=check;per_hand_held[side]=probe
        grip_offsets[side]=(distance*chosen_direction).tolist();approach_directions[side]=preferred
        if not check['feasible']:raise ValueError('Native grip has no swept-clear pregrasp aperture: '+str(check))
    from .grasp_configuration_path import plan as plan_acquisition,sample as sample_acquisition,path_scale,path_fingers,path_rotations
    acquisition={}
    for side in clip['active_hands']:
        if side in observed_paths:
            acquisition[side]=observed_paths[side];continue
        try:path,cols,evidence=plan_acquisition(model,held,held_object,names,side,apertures[side],np.array(grip_offsets[side]))
        except ValueError as error:
            import subprocess
            failure=dict(complete=False,accepted=False,training_gate_passed=False,clip=clip['clip'],side=side,error=str(error),revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_manifest_sha256=digest(a.references/'manifest.json'),grip_source_sha256=digest(source_report),acquisition_diagnostic=getattr(error,'evidence',{}),body_candidate_not_generated=True)
            (a.output/'acquisition_failure.json').write_text(json.dumps(failure,indent=2));raise
        acquisition[side]=(path,cols,evidence)
    acquisition_seconds=max(v[2]['minimum_duration_s'] for v in acquisition.values())
    change=max(float(abs(finger_physical[[j for j,n in enumerate(names[29:]) if n.startswith(side+'_')]]-apertures[side][[j for j,n in enumerate(names[29:]) if n.startswith(side+'_')]]).max()) for side in clip['active_hands'])
    extension=None;original_frames=len(Q)
    if release:
        minimum_steps=int(np.ceil(max(1.875*change/2.3,acquisition_seconds)*30))
        departure=max(departure,opening_start+minimum_steps)
        # A longer native-speed finger opening must not compress an entire
        # table-to-neutral arm return into the old six-frame minimum. Bound
        # the quintic return's peak Cartesian/angular/joint speeds as well.
        withdrawal=[];dep=min(departure,len(Q)-1);finish=min(returned,len(Q)-1)
        object_basis=Rotation.from_quat(objects[dep,[4,5,6,3]]).as_matrix()
        for side,(pgrip,Bgrip) in relative.items():
            model.pose(neutral[finish],objects[finish],names,collisions=False)
            body=model.m.body(side+'_wrist_yaw_link').id
            position=model.R@model.d.xpos[body]+model.t;basis=model.R@model.d.xmat[body].reshape(3,3)
            travel=float(np.linalg.norm(position-(objects[dep,:3]+object_basis@pgrip)))
            angle=float(Rotation.from_matrix(basis@(object_basis@Bgrip).T).magnitude())
            cols=[7+j for j,n in enumerate(names) if n.startswith(side+'_') and any(k in n for k in ['shoulder','elbow','wrist'])]
            joint_change=float(abs(neutral[finish,cols]-Q[dep,cols]).max())
            seconds=max(1.875*travel/.8,1.875*angle/4.,1.875*joint_change/6.,.2)
            withdrawal.append(dict(side=side,wrist_travel_m=travel,wrist_rotation_rad=angle,source_arm_change_rad=joint_change,minimum_duration_s=seconds))
        withdrawal_steps=int(np.ceil(max(v['minimum_duration_s'] for v in withdrawal)*30))
        returned=max(returned,departure+withdrawal_steps)
        if returned>=len(Q):
            extra=returned+1-len(Q)
            if extra>60:raise ValueError('Actuator-feasible supported release needs more than two seconds of extra time; revise the grasp hypothesis')
            np.testing.assert_allclose(np.diff(clock),1/30,atol=1.e-8)
            extension=dict(extra_frames=extra,extra_seconds=extra/30,original_frames=original_frames,source_reference_sha256=clip['reference_sha256'],reason='Keep the supported ending fixed while allowing native-speed finger opening before withdrawal; source video ends are repeated, never reconstructed')
            np.testing.assert_allclose(clock,np.arange(len(clock))/30,atol=1.e-12,rtol=0.)
            clock=np.arange(len(clock)+extra)/30
            def pad(value):return np.concatenate([value,np.repeat(value[-1:],extra,axis=0)])
            Q,objects,rawworld,neutral=[pad(v) for v in [Q,objects,rawworld,neutral]]
        end=departure;release['finger_opening_interval_frames']=[opening_start,departure];release['neutral_return_frame']=returned
        release['g1_timing_adaptation']=dict(source_annotation=source_timing,maximum_opening_joint_change_rad=change,opening_velocity_bound_rad_s=2.3,minimum_opening_duration_s=minimum_steps/30,opened_hand_target='Swept-clear aperture; full neutral straightening is not needed before withdrawal',reason='Finish actuator-feasible opening before beginning withdrawal; preserve the observed withdrawal arc')
        release['g1_timing_adaptation']['withdrawal_rate_bound']=dict(per_hand=withdrawal,minimum_return_frames=withdrawal_steps,cartesian_speed_bound_m_s=.8,angular_speed_bound_rad_s=4.,joint_speed_bound_rad_s=6.,scope='Necessary timing lower bound for the proposed smooth return, not a swept or dynamic feasibility certificate')
    duration=max(.35,1.875*change/2.3,acquisition_seconds)
    if duration>clock[start]-1/30:raise ValueError('Checked acquisition path needs more time before source lift-off; retime the supported approach explicitly')
    arrival=max(1,start-int(np.ceil(duration*30)));duration=clock[start]-clock[arrival]
    alpha=smooth(clock/max(clock[arrival],1e-6));targets={};arrays={};guess=Q.copy()
    for side,(pgrip,Bgrip) in relative.items():
        rawp=[];rawB=[];sourcep=[];sourceB=[]
        for i in range(len(Q)):
            # Preserve the already reviewed, grounded robot approach as a dense
            # prior; raw human retargeting remains separate provenance evidence.
            model.pose(Q[i],objects[i],names,collisions=False);b=model.m.body(side+'_wrist_yaw_link').id;rawp.append(model.R@model.d.xpos[b]+model.t);rawB.append(model.R@model.d.xmat[b].reshape(3,3))
            if release:
                model.pose(rawworld[i],objects[i],names,collisions=False);sourcep.append(model.R@model.d.xpos[b]+model.t);sourceB.append(model.R@model.d.xmat[b].reshape(3,3))
        rawp=np.array(rawp);rawB=np.array(rawB);objectR=Rotation.from_quat(objects[:,[4,5,6,3]]).as_matrix();goal=objects[:,:3]+np.einsum('nij,j->ni',objectR,pgrip);orient=objectR@Bgrip
        pregrasp_offset=np.einsum('nij,j->ni',objectR,O.T@np.array(grip_offsets[side]))
        closing=smooth((clock-clock[arrival])/duration)
        progress=np.clip((clock-clock[arrival])/duration,0.,1.)
        acquisition_path,acquisition_cols,acquisition_evidence=acquisition[side]
        acquisition_samples=sample_acquisition(acquisition_path,progress,path_scale(acquisition_evidence),acquisition_evidence)
        acquisition_offset=np.einsum('nij,nj->ni',objectR,acquisition_samples[:,:3]@O)
        acquisition_rotation=path_rotations(acquisition_samples,acquisition_evidence,objectR,O)
        model.pose(Q[0],objects[0],names,collisions=False);p0=model.R@model.d.xpos[b]+model.t;B0=model.R@model.d.xmat[b].reshape(3,3)
        position=rawp+(1-alpha[:,None])*(p0-rawp[0])+alpha[:,None]*(goal[arrival]+pregrasp_offset[arrival]-rawp[arrival])
        correction=Slerp([0.,1.],Rotation.from_matrix(np.array([B0@rawB[0].T,acquisition_rotation[arrival]@orient[arrival]@rawB[arrival].T])))
        rotation=correction(alpha).as_matrix()@rawB;position[arrival:end+1]=goal[arrival:end+1]+(1-closing[arrival:end+1,None])*pregrasp_offset[arrival:end+1];rotation[arrival:end+1]=orient[arrival:end+1]
        position[arrival:start+1]=goal[arrival:start+1]+acquisition_offset[arrival:start+1]
        rotation[arrival:start+1]=acquisition_rotation[arrival:start+1]@orient[arrival:start+1]
        if end<len(Q)-1:
            finish=returned if release else len(Q)-1
            model.pose(neutral[finish],objects[finish],names,collisions=False);neutral_p=model.R@model.d.xpos[b]+model.t;neutral_B=model.R@model.d.xmat[b].reshape(3,3)
            u=smooth((clock[end:]-clock[end])/max(clock[finish]-clock[end],1e-9));position[end:]=(1-u[:,None])*goal[end:]+u[:,None]*(neutral_p if release else rawp[end:])
            rotation[end:]=Slerp([0.,1.],Rotation.from_matrix(np.array([orient[end],neutral_B])))(u).as_matrix()
        if release:
            # Follow the dense source withdrawal arc from supported load
            # transfer, rather than cutting a straight line through the object.
            depart=departure;finish=returned;sourcep=np.array(sourcep);sourceB=np.array(sourceB)
            u=smooth((clock[depart:]-clock[depart])/max(clock[finish]-clock[depart],1e-9))
            route=goal[depart]+sourcep[depart:]-sourcep[depart]
            endpoint=goal[depart]+sourcep[finish]-sourcep[depart]
            position[depart:]=route+u[:,None]*(neutral_p-endpoint)
            routeB=sourceB[depart:]@sourceB[depart].T@orient[depart]
            endpointB=sourceB[finish]@sourceB[depart].T@orient[depart]
            adjustment=Slerp([0.,1.],Rotation.from_matrix(np.array([np.eye(3),neutral_B@endpointB.T])))(u).as_matrix()
            rotation[depart:]=adjustment@routeB
            position[finish:]=neutral_p;rotation[finish:]=neutral_B
            reverse=sample_acquisition(acquisition_path,1-np.clip((clock-clock[opening_start])/max(clock[departure]-clock[opening_start],1e-9),0.,1.),path_scale(acquisition_evidence),acquisition_evidence)
            reverse_offset=np.einsum('nij,nj->ni',objectR,reverse[:,:3]@O)
            position[opening_start:departure]=goal[opening_start:departure]+reverse_offset[opening_start:departure]
            reverse_rotation=path_rotations(reverse,acquisition_evidence,objectR,O)
            rotation[opening_start:departure]=reverse_rotation[opening_start:departure]@orient[opening_start:departure]
            position[departure:]+=(1-u[:,None])*pregrasp_offset[departure:]
        arrays[side+'_position_world']=position;arrays[side+'_rotation_world']=rotation
        selected=[7+j for j,n in enumerate(names) if n.startswith(side+'_') and any(k in n for k in ['shoulder','elbow','wrist'])]
        guess[:,selected]=(1-alpha[:,None])*Q[:,selected]+alpha[:,None]*held[selected]
    physical=Q[:,36:].copy();command=physical.copy()
    for side in clip['active_hands']:
        cols=[j for j,n in enumerate(names[29:]) if n.startswith(side+'_')];opened=apertures[side][cols];begin=clock[arrival]
        opening=smooth(clock/max(begin,.1));closing=smooth((clock-begin)/duration)
        physical[:,cols]=(1-opening[:,None])*Q[0,36+np.array(cols)]+opening[:,None]*opened
        physical[:,cols]=(1-closing[:,None])*physical[:,cols]+closing[:,None]*finger_physical[cols]
        physical[arrival:start+1,cols]=path_fingers(sample_acquisition(acquisition[side][0],np.clip((clock[arrival:start+1]-clock[arrival])/duration,0.,1.),path_scale(acquisition[side][2]),acquisition[side][2]),acquisition[side][2])
        if end<len(Q)-1:
            u=smooth((clock[end:]-clock[end])/max(clock[-1]-clock[end],1e-9));physical[end:,cols]=(1-u[:,None])*finger_physical[cols]+u[:,None]*Q[-1,36+np.array(cols)]
        if release:
            u=smooth((clock-clock[opening_start])/max(clock[departure]-clock[opening_start],1e-9))
            physical[opening_start:,cols]=(1-u[opening_start:,None])*finger_physical[cols]+u[opening_start:,None]*opened
            physical[opening_start:departure+1,cols]=path_fingers(sample_acquisition(acquisition[side][0],1-np.clip((clock[opening_start:departure+1]-clock[opening_start])/max(clock[departure]-clock[opening_start],1e-9),0.,1.),path_scale(acquisition[side][2]),acquisition[side][2]),acquisition[side][2])
        command[:,cols]=physical[:,cols]+closing[:,None]*(finger_command[cols]-finger_physical[cols])
        if release:
            release_strength=smooth((clock-clock[opening_start])/max(clock[departure]-clock[opening_start],1e-9))
            command[:,cols]-=release_strength[:,None]*closing[:,None]*(finger_command[cols]-finger_physical[cols])
        if side in observed_paths:
            from .observed_acquisition_path import motor
            evidence=acquisition[side][2]
            command[arrival:start+1,cols]=motor(evidence,np.clip((clock[arrival:start+1]-clock[arrival])/duration,0.,1.))
            if release:
                command[opening_start:departure+1,cols]=motor(evidence,1-np.clip((clock[opening_start:departure+1]-clock[opening_start])/max(clock[departure]-clock[opening_start],1e-9),0.,1.))
    projection={}
    for side in clip['active_hands']:
        reachable,projection[side]=project_workspace(model,per_hand_held[side],held_object,names,side,arrays[side+'_position_world'],arrays[side+'_rotation_world'],physical,objects,arrival,direction=approach_directions[side])
        # This helper shifts only the OPEN approach before wrist arrival. It
        # is collision clearance, not a projection of an unreachable loaded
        # grip. Removing it lets one finger push the prop before opposition.
        np.testing.assert_array_equal(reachable[arrival:],arrays[side+'_position_world'][arrival:])
        arrays[side+'_workspace_initialization_world']=reachable
        arrays[side+'_position_world']=reachable
        projection[side]['application']='Open-hand approach clearance before wrist arrival only. Loaded grasp targets are bitwise unchanged; this is not an arm-reach projection.'
        if release:
            arrays[side+'_position_world'],projection[side]['release']=project_release(model,per_hand_held[side],held_object,names,side,arrays[side+'_position_world'],arrays[side+'_rotation_world'],physical,objects,departure,departure,direction=approach_directions[side])
    arrays.update(time=clock,finger_physical_target=physical,finger_command_proposal=command,initial_joint_guess=guess[:,7:])
    if release:
        u=smooth((clock-clock[opening_start])/max(clock[returned]-clock[opening_start],1e-9))
        arrays['body_posture_target']=(1-u[:,None])*Q[:,7:]+u[:,None]*neutral[:,7:]
    file=a.output/'targets.npz';np.savez(file,**arrays)
    metadata=dict(clip=clip['clip'],complete=True,accepted=False,method=__doc__,native_search_report_sha256=None if a.geometric_grip else digest(source_report),grip_initialization_sha256=digest(source_report),grip_source_kind='unqualified_geometric_initialization' if a.geometric_grip else 'native_grasp_measurement',native_case=case,raw_retargeting_sha256=digest(rawpath),original_reference_sha256=clip['reference_sha256'],physical_vs_command_separated=True,production_changed=False,pregrasp_aperture=opening_audits,workspace_projection=projection,native_grip_wrist_offset_world_m=grip_offsets,wrist_arrival_frame=arrival,grasp_frame=start,annotated_grasp_frame=annotated_start,closure_duration_s=float(duration),contact_release_evidence=release,grasp_hypothesis_only=True,full_pickup_validated=False,dense_prior='Previously reviewed robot reference; raw JOSH/Holosoma supplies reviewed neutral arm return when explicit release evidence is present')
    metadata['wrist_offset_application']='Pregrasp insertion fades to zero during closure, reverses during supported opening, and joins a cleared withdrawal. Original object-relative closed grip is preserved.'
    metadata['supported_release_tail_extension']=extension
    metadata['acquisition_configuration_paths']={side:v[2] for side,v in acquisition.items()}
    if observed_paths:metadata['source_full_acquisition_screen_failed']=report['source_full_acquisition_screen_failed']
    (a.output/'targets.json').write_text(json.dumps(metadata,indent=2));refs=a.output/'references';refs.mkdir();new=copy.deepcopy(manifest)
    for c in new['clips']:
        if extension and c['clip']==clip['clip']:
            with np.load(a.references/c['reference']) as z:parent_data={k:z[k].copy() for k in z.files}
            for key,value in parent_data.items():
                if value.ndim and len(value)==original_frames:parent_data[key]=np.concatenate([value,np.repeat(value[-1:],extension['extra_frames'],axis=0)])
            parent_data['time']=clock
            np.savez(refs/c['reference'],**parent_data)
            c.update(reference_sha256=digest(refs/c['reference']),frames=len(clock),last_timestamp_s=float(clock[-1]),supported_release_tail_extension=extension)
        else:(refs/c['reference']).symlink_to((a.references/c['reference']).resolve())
        if c['clip']==clip['clip']:
            if clip.get('measured_loaded_contact_reference'):c['measured_loaded_contact_reference']=clip['measured_loaded_contact_reference']
            c['motion_revision_interval_frames']=[0,len(Q)-1]
            if 'grasp_posture_lock' in c:
                c.setdefault('superseded_grasp_posture_locks',[]).append(c.pop('grasp_posture_lock'))
            if 'native_tracking_clearance' in c:
                c.setdefault('superseded_tracking_scenarios',[]).append(dict(reason='New grip hypothesis; regenerate error scenario from a fresh full replay',evidence=c.pop('native_tracking_clearance')))
            c['grasp_motion_targets']=dict(path=str(file),sha256=digest(file),metadata=str(a.output/'targets.json'))
            # A settled physical grip is a posture, not a sequence of fresh
            # finger IK solutions. Retain it during loaded transport while
            # allowing the existing small geometric correction envelope.
            if report.get('search_complete') or a.geometric_grip:
                loaded_end=(release['finger_opening_interval_frames'][0]-1) if release else end
                c['grasp_posture_lock']=dict(joint_names=[n for n in names[29:] if any(n.startswith(s+'_') for s in c['active_hands'])],interval_frames=[start,loaded_end],from_grasp_targets=True,tolerance_rad=.02,evidence=dict(grip_initialization_sha256=digest(source_report),source_kind=metadata['grip_source_kind'],physical_grip_data_sha256=digest(native),reason='Preserve this explicitly unqualified posture hypothesis while fitting transport; approach and supported release stay independently editable. Full native pickup remains mandatory.'))
            if release:
                c['contact_release_evidence']=release;c['contact_interval'][1]=departure
                # This module replaces the complete grip/approach hypothesis.
                # A preceding release-only repair boundary cannot constrain it.
    (refs/'manifest.json').write_text(json.dumps(new,indent=2))
    # Expose the ordinary immutable candidate/seed contract. Physical source
    # files are unchanged at this target-generation step; report completion
    # describes the export, never successful fitting or pickup.
    prior=a.references.parent/'report.json';receipt=json.loads(prior.read_text()) if prior.exists() else {}
    rows=[]
    for c in new['clips']:
        row=next((v for v in receipt.get('clips',[]) if v['clip']==c['clip']),None)
        metrics=row.get('metrics',{}).get('candidate') if row else None
        if metrics is None or (extension and c['clip']==clip['clip']):
            m=RegisteredModel(refs,c);t,V,O,n=m.load();metrics=audit(m,t,V,O,n,True)
        rows.append(dict(clip=c['clip'],metrics=dict(candidate=metrics)))
    states=a.output/'states';states.mkdir()
    seed=Q.copy()
    if observed_paths:
        # The new grasp can differ substantially from the historical finger
        # branch. Bounds around that obsolete branch would reject initialization
        # before the solver can even test the new physical targets. Change only
        # the unpromoted seed, never the parent reference or its root/body.
        seed[:,36:]=physical
        m=RegisteredModel(refs,next(c for c in new['clips'] if c['clip']==clip['clip']))
        next(row for row in rows if row['clip']==clip['clip'])['metrics']['candidate']=audit(m,clock,seed,objects,names,True)
    np.savez(states/(clip['clip']+'_candidate.npz'),time=clock,qpos=seed,object_pose_wxyz=objects,joint_names=np.array(names))
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,executable=False,training_gate_passed=False,method='Dense target export; any bounded stationary source-end extension is explicitly attributed',unpromoted_physical_finger_seed_from_new_targets=bool(observed_paths),parent_reference_changed=False,supported_release_tail_extension=extension,focus_clip=clip['clip'],calibration=clip['kinematic_calibration'],source_manifest_sha256=digest(a.references/'manifest.json'),clips=rows),indent=2))
    source_bundle=a.references.parent/'bundle.json'
    if not source_bundle.exists():
        # Staging keeps references in candidate/references and its exact
        # native assets beside candidate/. Follow only that declared binding.
        staged_bundle=a.references.parent.parent/'bundle.json'
        if staged_bundle.exists() and Path(json.loads(staged_bundle.read_text())['reference_dir']).resolve()==a.references.resolve():
            source_bundle=staged_bundle
    if source_bundle.exists():
        bundle=json.loads(source_bundle.read_text());assert Path(bundle['reference_dir']).resolve()==a.references.resolve()
        bundle['reference_dir']=str(refs.resolve());bundle['dense_grasp_target_export_sha256']=digest(a.output/'report.json');(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    print('DENSE_GRASP_TARGETS',clip['clip'])


if __name__=='__main__':main()
