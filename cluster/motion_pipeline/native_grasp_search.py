"""Native, policy-free search over existing digit closure and reference opposition.

This runs only inside the explicitly isolated hold fixture. It does not install
controls into a policy, change masses/materials/gains, or certify free-body robot
execution. All object motion after initialization is simulated.
"""
from pathlib import Path
import hashlib,json,time
import os
import numpy as np
import torch


def deepest_contact_witnesses(separations,points,normals,counts,starts):
    """Keep each pair's actual minimum-separation witness, including sparse rows."""
    counts=counts.reshape(-1).long();starts=starts.reshape(-1).long();sep=separations.reshape(-1)
    rows=torch.repeat_interleave(torch.arange(len(counts),device=counts.device),counts)
    flat=starts[rows]+torch.arange(len(rows),device=counts.device)-(counts.cumsum(0)-counts).repeat_interleave(counts)
    assert torch.isfinite(sep[flat]).all()
    minimum=torch.full((len(counts),),float('inf'),device=sep.device,dtype=sep.dtype);minimum.scatter_reduce_(0,rows,sep[flat],reduce='amin',include_self=True)
    first=torch.full((len(counts),),len(sep),device=counts.device,dtype=torch.long)
    first.scatter_reduce_(0,rows,torch.where(sep[flat]==minimum[rows],flat,len(sep)),reduce='amin',include_self=True)
    valid=counts>0;index=first.clamp(max=len(sep)-1)
    point=torch.where(valid[:,None],points[index],0.);normal=torch.where(valid[:,None],normals[index],0.)
    return torch.where(valid,minimum,1.),point,normal,valid


def motor_search_anchors(pools):
    """Include both clear-pose and attributed donor-command initializations."""
    anchors=[]
    for pool in pools:
        seed=pool[0]
        previous=seed.get('loaded_contact_hypothesis',{}).get('motor_search_seed',{}).get('previous_absolute_motor_reference')
        if previous is None:offset=np.zeros(14)
        else:
            physical_center=np.asarray(seed['motor_reference'],dtype=float)
            assert physical_center.shape==(14,) and np.isfinite(physical_center).all()
            offset=np.asarray(previous,dtype=float)-physical_center
        assert offset.shape==(14,) and np.isfinite(offset).all()
        anchors.append(offset)
    anchors=np.asarray(anchors)
    return anchors,np.minimum(-.15,anchors.min(0)-.15),np.maximum(.15,anchors.max(0)+.15)


def search(env,robot,obj,body,fingers,hold_times,support_pose,report,output):
    from vla_sonic.digit_control import closure_residual_targets,FINGER_NAMES
    output=Path(output);rng=np.random.default_rng(291229)
    assignment=env.motion_ids.cpu().numpy();groups=[np.flatnonzero(assignment==i) for i in range(6)]
    assert all(len(ids)==8 for ids in groups)
    device=env.device;n=env.num_envs;dt=env.physics_dt
    initial=env.motion_lib.get_motion_state(env.motion_ids,hold_times)
    fixed_root=torch.cat([initial['root_pos']+env.scene.env_origins,initial['root_rot']],dim=-1)
    fixed_joints=torch.cat([initial['dof_pos'],initial['finger_pos']],dim=-1)
    allidx=torch.cat([body,fingers]);lower=robot.data.soft_joint_pos_limits[:,fingers,0];upper=robot.data.soft_joint_pos_limits[:,fingers,1]
    object_initial=initial['object_poses'].clone();object_initial[:,:3]+=env.scene.env_origins
    low=np.r_[np.full(6,-.24),np.full(2,-.45)];high=np.r_[np.full(6,.24),np.full(2,.45)]
    means=np.tile(np.r_[np.full(6,.13),0.,0.],(6,1));std=np.tile(np.r_[np.full(6,.10),.24,.24],(6,1))
    document=json.loads(Path(os.environ['HS_RECONSTRUCTION_ASSETS']).read_text());settings=document.get('grasp_search_geometry');proposals=document.get('grasp_control_proposals')
    robust=document.get('grasp_search_robustness');motor_mode=bool(document.get('grasp_motor_reference_search'))
    if motor_mode:proposals=None
    if proposals:
        assert [c['clip'] for c in proposals]==[c['clip'] for c in env.motion_lib.manifest['clips']]
        means=np.array([c['parameters'] for c in proposals],dtype=float);assert means.shape==(6,8)
    from reference_diagnostics import RegisteredModel
    names=list(env.motion_lib.joint_names)+list(FINGER_NAMES)
    collision_models=[RegisteredModel(Path(document['reference_dir']),c) for c in env.motion_lib.manifest['clips']]
    floor_clearance=[]
    for clip,ids in enumerate(groups):
        eid=int(ids[0]);model=collision_models[clip]
        q=np.r_[initial['root_pos'][eid].cpu().numpy(),initial['root_rot'][eid].cpu().numpy(),fixed_joints[eid].cpu().numpy()]
        model.pose(q,initial['object_poses'][eid].cpu().numpy(),names,collisions=False)
        bottoms=[]
        for g in model.object_geoms:
            typ=model.m.geom_type[g]
            if typ in (5,3):
                axis=model.R@model.d.geom_xmat[g].reshape(3,3)[:,2]
                center=model.R@model.d.geom_xpos[g]+model.t;radius,half=model.m.geom_size[g,:2]
                bottoms.append(float(center[2]-abs(axis[2])*half-(radius if typ==3 else radius*np.sqrt(max(0.,1-axis[2]**2)))))
            else:bottoms.append(float(model.vertices(g)[:,2].min()))
        floor_clearance.append(min(bottoms))
    fixture=document.get('static_fixture_provenance',{});screen=fixture.get('screen_clip');screens=fixture.get('screen_clips',[screen] if screen else None)
    selected=[i for i,c in enumerate(env.motion_lib.manifest['clips']) if screens is None or c['clip'] in screens]
    assert selected and min(floor_clearance[i] for i in selected)>.15,'Isolated load screen is invalid: the global fall-catch floor can support the object. Raise the complete isolated pair; never change the task reference.'
    report['initial_fixture_floor_clearance_m']={c['clip']:floor_clearance[i] for i,c in enumerate(env.motion_lib.manifest['clips'])}
    planner=None
    if settings:
        from native_grasp_geometry import GeometryPlanner
        planner=GeometryPlanner(env,initial,body,fingers,settings['parent_report'],settings.get('template_root'))
        low=np.r_[low,planner.lower];high=np.r_[high,planner.upper]
        means=np.c_[np.array([(c.get('parameters') or c['profile_rad'])[:8] for c in planner.previous['cases']]),np.zeros((6,4))]
        std=np.tile(np.r_[np.full(6,.065),.12,.12,.018,.012,.018,.35],(6,1))
        if planner.pools is not None:
            low=np.r_[low,-.49];high=np.r_[high,7.49];means=np.c_[means,np.full(6,3.5)];means[:,6:8]=0.;std=np.c_[std,np.full(6,2.5)]
    if motor_mode:
        assert planner is not None and planner.pools is not None
        geometry_dimensions=len(low)
        motor_anchors,low,high=motor_search_anchors(planner.pools)
        means=np.zeros((6,14));std=np.full((6,14),.025)
    preload=float(document.get('grasp_acquisition_settle_seconds',.7 if planner is not None and planner.pools is not None else .3));assert .2<=preload<=1.5
    rounds=12 if planner is not None and planner.pools is not None else 8
    loaded_seed_pool=bool(planner is not None and planner.pools is not None and any(any(t.get('loaded_contact_hypothesis') for t in pool) for pool in planner.pools))
    if loaded_seed_pool:rounds=13
    if motor_mode:rounds=8
    proposal_validation=bool(document.get('grasp_proposal_validation_only',False))
    if proposal_validation:
        assert loaded_seed_pool and not motor_mode
        rounds=1
    exact_profiles=document.get('grasp_exact_profiles')
    if exact_profiles:
        assert not motor_mode and planner is not None
        rounds=1
    fixed_hypothesis=bool(document.get('grasp_validate_templates_only',False))
    incumbent_only=bool(document.get('grasp_validate_incumbent_only',False) or fixed_hypothesis)
    if incumbent_only:
        assert planner is not None and planner.pools is not None
        assert fixed_hypothesis or all(planner.pools[i][0].get('measured_native_incumbent') for i in selected)
        rounds=1
    acquisition_spec=document.get('grasp_acquisition_trajectory')
    if acquisition_spec:
        assert planner is None and not motor_mode and not robust and not document.get('grasp_transport_load')
        assert not report.get('prescribed_body_constraint_diagnostic') and not report.get('numerical_convergence_diagnostic')
        rounds=1
        report['native_acquisition_fixture']=dict(spec=acquisition_spec,physical_fingers_initialized_open=acquisition_spec.get('initialization','open')=='open',physical_fingers_prescribed_after_initialization=False,full_pickup_validated=False,temporary_support_seconds=preload,requires_full_scene_free_object_replay=True)
        report['raw_states_rate_hz']=1/dt;report['native_link_names']=list(robot.body_names)
        report['native_acquisition_contact_scope']='SDK hand/object minimum separation at 200 Hz for the complete approach/closure/hold; normal forces and dense calibrated geometry are separate evidence'
    best=[None]*6;baseline=[None]*6
    report.update(search_algorithm='Seeded cross-entropy search: 8 candidates per clip in parallel, 8 bounded rounds; incumbent retained.',
       search_seed=291229,search_environments=n,search_history=[],cases=[],
       search_variables=['left_thumb_closure','left_index_closure','left_middle_closure','right_thumb_closure','right_index_closure','right_middle_closure','left_reference_thumb_opposition','right_reference_thumb_opposition'],
       search_limits_rad=dict(lower=low.tolist(),upper=high.tolist()),
       search_limitations=['Prescribed body and isolated hand/object mechanics; no free-body policy success estimate.',
          'Reference thumb-opposition changes and closure profiles are diagnostic proposals only; production inputs/controller are unchanged.',
          'No arm/wrist geometry search in this control-space experiment.'])
    if robust:
        report['grasp_robustness_screen']=dict(method='Prescribed small six-dimensional wrist/body disturbance; freely simulated object must follow. Native gravity, finger gains and object properties unchanged. Isolated hypothesis screen, not a complete pickup.',translation_amplitude_m=[.015,.01,.01],rotation_amplitude_degrees=[8.,6.,8.],frequencies_hz=[.5,1.,1.5],shake_seconds=2.,settle_seconds=.5)
    if acquisition_spec:
        report.update(search_algorithm='Eight checksum-bound fixed native acquisition command trajectories; no learned controller or adaptive search',search_variables=['Prepared physical initialization, body/root trajectory and native finger motor-reference bank'],search_limitations=['Isolated body-prescribed acquisition and retention only; complete source-semantic task pickup and free-body policy execution remain unvalidated.'])
    def save():
        temporary=output/'report.json.tmp';temporary.write_text(json.dumps(report,indent=2,allow_nan=False));temporary.replace(output/'report.json')
    if planner:
        report.update(search_geometry=planner.provenance,parent_search_report=settings['parent_report'],baseline_definition='Prior digit-search controls with settled-grasp registration, zero wrist perturbation.',
          search_variables=report['search_variables']+planner.variable_names,search_limits_rad_or_m=dict(lower=low.tolist(),upper=high.tolist()))
        if planner.pools is not None:
            report['search_variables'].append('preshape_template_index');report['template_root']=settings['template_root']
            report['search_algorithm']='Eight force-direction patterns crossed with eight preshapes, then four bounded cross-entropy refinement rounds; 48 parallel scenes.'
            report['baseline_definition']='Measured native incumbent with exact motor references and zero extra controls when provided; otherwise first template with positive 0.20-rad closing commands. Isolated diagnostic, not a policy.'
    if incumbent_only:
        report.update(search_algorithm='Eight exact measured-incumbent repetitions per selected clip; no search.',incumbent_validation_only=True,raw_states_rate_hz=1/dt,native_link_names=list(robot.body_names))
        if fixed_hypothesis:report.update(search_algorithm='Eight exact fixed-hypothesis repetitions per selected clip; no search.',incumbent_validation_only=False,fixed_hypothesis_validation_only=True)
    elif loaded_seed_pool:
        report.update(search_algorithm='Exact synthetic loaded-seed controls first, eight force-direction patterns, then four bounded cross-entropy rounds.',synthetic_loaded_seeds_tested_without_extra_closure=True)
    if motor_mode:
        report.update(search_algorithm='Eight bounded rounds over fourteen offline motor-reference offsets, retaining exact measured-grip body and physical initialization.',search_variables=[n+'_motor_offset' for n in FINGER_NAMES],search_limits_rad=dict(lower=low.tolist(),upper=high.tolist()),offline_motor_reference_search=True,policy_actions_changed=False)
        report['motor_search_initialization']=dict(donor_offsets_rad=motor_anchors.tolist(),method='Retain clear physical-pose center and explicitly test attributed donor absolute commands, their midpoint and nearby proposals. Native target clamping and physics unchanged; no donor qualification inherited.')
    if proposal_validation:report.update(search_algorithm='One exact loaded-proposal bank replay; no additional digit controls or adaptive search.',loaded_proposal_validation_only=True)
    if exact_profiles:report.update(search_algorithm='One checksum-bound, data-defined reference proposal bank; no adaptive search.',exact_reference_profile_bank=True)
    if acquisition_spec:report.update(search_algorithm='Eight checksum-bound open-hand approach/closure recipes; one round, no adaptive search',baseline_definition='First open-hand recipe, not the retained closed-hand donor; no acquisition result inherited',donor_root_and_body_not_a_task_trajectory=True)
    report['hold_preload']=dict(duration_s=preload,method='Physical support while fingers acquire the object; support then withdraws. Object is initialized once per trial.')
    save()
    for iteration in range(rounds):
        profiles=np.zeros((n,len(low)))
        for clip,ids in enumerate(groups):
            samples=np.clip(rng.normal(means[clip],std[clip],size=(8,len(low))),low,high)
            if acquisition_spec:
                samples=np.zeros((8,len(low)))
            elif exact_profiles:
                samples=np.asarray(exact_profiles[env.motion_lib.manifest['clips'][clip]['clip']],dtype=float)
                assert samples.shape==(8,len(low)) and np.isfinite(samples).all() and (samples>=low).all() and (samples<=high).all()
            elif motor_mode:
                samples[0]=0. if best[clip] is None else best[clip]['parameters']
                samples[1]=means[clip]
                if np.any(motor_anchors[clip]):
                    anchor=motor_anchors[clip]
                    samples[2]=anchor
                    samples[3]=.5*anchor
                    samples[4]=np.clip(anchor+rng.normal(0.,.025,14),low,high)
                    samples[5]=np.clip(.75*anchor,low,high)
                    samples[6]=np.clip(1.25*anchor,low,high)
            elif incumbent_only:
                samples=np.zeros((8,len(low)))
            elif planner is not None and planner.pools is not None and iteration<(9 if loaded_seed_pool else 8):
                samples=np.zeros((8,len(low)))
                pattern=iteration-(1 if loaded_seed_pool else 0)
                signs=np.array([1. if not pattern&(1<<j) else -1. for j in range(3)])
                samples[:,:6]=np.tile(signs,2)*.20;samples[:,12]=np.arange(8)
                if loaded_seed_pool and iteration==0:samples[:,:8]=0.
                if planner.pools[clip][0].get('measured_native_incumbent'):
                    samples[0]=0. # Exact positive control, including separate screened motor targets.
            elif iteration==0:
                if planner:
                    samples=np.tile(means[clip],(8,1))
                    samples[:,8:12]=np.array([[0,0,0,0],[0,0,0,.5],[0,0,0,-.5],[-.025,0,0,0],[-.025,0,0,.5],[-.025,0,0,-.5],[-.045,0,0,.7],[-.045,0,0,-.7]])
                    if planner.pools is not None:samples[:,8:12]=0.;samples[:,12]=np.arange(8)
                elif proposals:
                    samples[0]=means[clip];samples[1]=0.
                else:
                    samples[:6]=0.
                    for j,bias in enumerate([0.,.05,.10,.15,.20,.235]):samples[j,:6]=bias
            else:
                samples[0]=best[clip]['parameters'];samples[1]=means[clip]
            active=env.motion_lib.manifest['clips'][clip]['active_hands']
            if proposals and not robust:samples[:,6:8]=0. # Robust proposals are later baked into fourteen references and retested with six-axis controls only.
            if motor_mode:
                for j,name in enumerate(FINGER_NAMES):
                    if not any(name.startswith(s+'_') for s in active):samples[:,j]=0.
            else:
                for side,cols,opposition in [('left',slice(0,3),6),('right',slice(3,6),7)]:
                    if side not in active:samples[:,cols]=0.;samples[:,opposition]=0.
            profiles[ids]=samples
        controls=torch.as_tensor(profiles,dtype=torch.float32,device=device)
        geometry_profiles=np.zeros((n,geometry_dimensions)) if motor_mode else profiles
        reference=initial['finger_pos'].clone() if planner is None else torch.as_tensor(planner.command_references(geometry_profiles),device=device,dtype=initial['finger_pos'].dtype)
        if planner is None and document.get('grasp_motor_reference_overrides'):
            for clip,ids in enumerate(groups):
                name=env.motion_lib.manifest['clips'][clip]['clip'];value=document['grasp_motor_reference_overrides'].get(name)
                if value is not None:
                    assert len(value)==14;reference[torch.as_tensor(ids,device=device)]=torch.as_tensor(value,device=device,dtype=reference.dtype)
        if motor_mode:reference+=controls;commands=torch.zeros((n,6),device=device)
        else:
            reference[:,0]+=controls[:,6];reference[:,7]+=controls[:,7]
            commands=torch.atanh(torch.clamp(controls[:,:6]/.25,-.999,.999))
        targets=closure_residual_targets(reference,commands,lower,upper)
        geometry=None;episode_joints=fixed_joints;episode_body=initial['dof_pos'];episode_root=fixed_root
        if planner:
            planned,geometry=planner.plan(geometry_profiles)
            episode_joints=torch.as_tensor(planned[:,7:],device=device,dtype=fixed_joints.dtype)
            episode_body=episode_joints[:,:29]
            episode_root=torch.as_tensor(planned[:,:7],device=device,dtype=fixed_root.dtype);episode_root[:,:3]+=env.scene.env_origins
        acquisition=None
        if acquisition_spec:
            from native_grip_acquisition import AcquisitionTrajectory
            acquisition=AcquisitionTrajectory(acquisition_spec,env,groups,episode_root,episode_joints,targets,names)
            episode_root=acquisition.initial_root;episode_joints=acquisition.initial_joints;episode_body=episode_joints[:,:29]
        env.reset();robot.write_root_pose_to_sim(episode_root)
        if report.get('prescribed_body_constraint_diagnostic',{}).get('lock_body_joint_limits'):
            limits=torch.stack([episode_body-1.e-6,episode_body+1.e-6],dim=-1)
            robot.write_joint_position_limit_to_sim(limits,joint_ids=body,warn_limit_violation=False)
            report['prescribed_body_constraint_diagnostic']['joint_limit_halfwidth_rad']=1.e-6
        robot.write_root_velocity_to_sim(torch.zeros((n,6),device=device))
        robot.write_joint_state_to_sim(episode_joints,torch.zeros_like(episode_joints),joint_ids=allidx)
        initial_targets=acquisition.sample(0.)[2] if acquisition is not None else targets
        robot.set_joint_position_target(initial_targets,joint_ids=fingers)
        last_targets=initial_targets.clone()
        obj.write_root_pose_to_sim(object_initial);obj.write_root_velocity_to_sim(torch.zeros((n,6),device=device))
        support=env.scene['grip_support'];support.write_root_pose_to_sim(support_pose)
        support.write_root_velocity_to_sim(torch.zeros((n,6),device=device))
        env.sim.forward();env.scene.update(dt=dt)
        if acquisition is not None:
            # SDK contact data describes the previous solved step. Solve one
            # open-hand step so stale positive-control contacts cannot become
            # this trial's initial contact evidence. No object/finger reset.
            robot.set_joint_position_target(episode_body,joint_ids=body)
            env.scene.write_data_to_sim();env.sim.physics_sim_view.update_articulations_kinematic()
            env.sim.step(render=False);env.scene.update(dt=dt)
            report['native_acquisition_fixture']['initial_open_contact_sync_seconds']=dt
            report['native_acquisition_fixture']['no_object_or_finger_state_resets_after_open_initialization']=True
        frames=[];withdrawn=False;duration=(2.5 if robust else 2.)+preload
        if document.get('grasp_transport_load'):
            from grasp_transport_load import build
            duration,roots,velocities,expected_motion,transport_evidence=build(document,env.motion_lib.manifest,assignment,dt,preload,episode_root,object_initial,env.scene.env_origins)
            report['task_transport_load_screen']=transport_evidence
            report['grasp_robustness_screen']=dict(method='Isolated rigid wrist-pair replay of attributed task transport; no acquisition, room/body-clearance or release certificate.')
        elif robust:
            from scipy.spatial.transform import Rotation
            from isaaclab.utils.math import quat_mul
            time_grid=np.arange(int(round(duration/dt))+1)*dt-preload
            phase=np.clip(time_grid,0.,2.);wave=np.sin(2*np.pi*phase[:,None]*np.array([.5,1.,1.5]))
            u=np.clip(phase/.3,0.,1.);wave*= (u*u*u*(10+u*(-15+6*u)))[:,None]
            rotation=Rotation.from_euler('xyz',wave*np.deg2rad([8.,6.,8.]));shift=wave*np.array([.015,.01,.01])
            T=torch.as_tensor(rotation.as_matrix(),device=device,dtype=fixed_root.dtype)
            quat=torch.as_tensor(rotation.as_quat()[:,[3,0,1,2]],device=device,dtype=fixed_root.dtype)
            offset=torch.as_tensor(shift,device=device,dtype=fixed_root.dtype)
            centers=object_initial[:,:3]
            root_position=centers[None]+torch.einsum('tij,nj->tni',T,episode_root[:,:3]-centers)+offset[:,None]
            root_rotation=quat_mul(quat[:,None,:].expand(-1,n,-1).reshape(-1,4),episode_root[None,:,3:].expand(len(quat),-1,-1).reshape(-1,4)).reshape(-1,n,4)
            roots=torch.cat([root_position,root_rotation],dim=-1)
            linear=torch.gradient(root_position,spacing=dt,dim=0)[0]
            angular=np.zeros((len(rotation),3));angular[:-1]=(rotation[1:]*rotation[:-1].inv()).as_rotvec()/dt;angular[-1]=angular[-2]
            velocities=torch.cat([linear,torch.as_tensor(angular,device=device,dtype=fixed_root.dtype)[:,None].expand(-1,n,-1)],dim=-1)
            expected_position=centers[None]+offset[:,None]
            expected_rotation=quat_mul(quat[:,None,:].expand(-1,n,-1).reshape(-1,4),object_initial[None,:,3:].expand(len(quat),-1,-1).reshape(-1,4)).reshape(-1,n,4)
            expected_motion=torch.cat([expected_position-env.scene.env_origins[None],expected_rotation],dim=-1).cpu().numpy()
        for step in range(int(round(duration/dt))+1):
            stamp=step*dt-preload
            if step%100==0:
                report['progress']=dict(stage='native_acquisition' if acquisition is not None else 'native_hold',round=iteration,step=step,total_steps=int(round(duration/dt)),simulation_time_s=stamp,updated_unix=time.time());save()
                print('NATIVE_PROGRESS',report['progress'],flush=True)
            if stamp>=-dt/2 and not withdrawn:
                away=support_pose.clone();away[:,2]-=2.;support.write_root_pose_to_sim(away);withdrawn=True
            requested_body,requested_velocity,requested_targets=(acquisition.sample(step*dt) if acquisition is not None else (episode_body,torch.zeros_like(episode_body),targets))
            requested_targets=torch.maximum(lower,torch.minimum(upper,requested_targets))
            if step%(1 if incumbent_only or acquisition is not None or report.get('prescribed_body_constraint_diagnostic') else 4)==0:
                frames.append(dict(time=stamp,
                    qpos=torch.cat([robot.data.root_pos_w-env.scene.env_origins,robot.data.root_quat_w,robot.data.joint_pos[:,allidx]],dim=-1).cpu().numpy(),
                    object_pose_wxyz=torch.cat([obj.data.root_pos_w-env.scene.env_origins,obj.data.root_quat_w],dim=-1).cpu().numpy(),
                    finger_torque=robot.data.applied_torque[:,fingers].cpu().numpy(),expected_object=(expected_motion[step] if robust else initial['object_poses'].cpu().numpy())))
                object_sensor=env.scene['grasp_object_contacts']
                frames[-1].update(object_velocity=obj.data.root_state_w[:,7:].cpu().numpy(),object_total_contact_force=object_sensor.data.net_forces_w.squeeze(1).cpu().numpy(),object_hand_contact_force=object_sensor.data.force_matrix_w.squeeze(1).cpu().numpy())
                if incumbent_only or acquisition is not None or report.get('prescribed_body_constraint_diagnostic'):
                    links=robot.root_physx_view.get_link_transforms()
                    frames[-1].update(native_link_position=(links[:,:,:3]-env.scene.env_origins[:,None,:]).cpu().numpy(),native_link_quaternion_wxyz=links[:,:,[6,3,4,5]].cpu().numpy())
                if acquisition is not None:
                    _,points,normals,separations,counts,starts=object_sensor.contact_physx_view.get_contact_data(dt=dt)
                    minimum,points,normals,valid=deepest_contact_witnesses(separations,points,normals,counts,starts)
                    minimum=object_sensor._view_rows(minimum,len(report['object_contact_filter_bodies'])).reshape(n,len(report['object_contact_filter_bodies']))
                    valid=object_sensor._view_rows(valid,len(report['object_contact_filter_bodies'])).reshape(n,-1)
                    points=object_sensor._view_rows(points,len(report['object_contact_filter_bodies']),3).reshape(n,-1,3)-env.scene.env_origins[:,None,:]
                    points=torch.where(valid[:,:,None],points,0.);normals=object_sensor._view_rows(normals,len(report['object_contact_filter_bodies']),3).reshape(n,-1,3)
                    frames[-1].update(body_target=requested_body.cpu().numpy(),finger_command_reference=requested_targets.cpu().numpy(),finger_target_applied=last_targets.cpu().numpy(),native_contact_min_separation=minimum.cpu().numpy(),native_contact_point_world=points.cpu().numpy(),native_contact_normal_world=normals.cpu().numpy(),native_contact_valid=valid.cpu().numpy())
            if step==int(round(duration/dt)):break
            current_root,current_root_velocity=(acquisition.sample_root(step*dt) if acquisition is not None else (roots[step],velocities[step]) if robust or document.get('grasp_transport_load') else (episode_root,torch.zeros((n,6),device=device)))
            robot.write_root_pose_to_sim(current_root);robot.write_root_velocity_to_sim(current_root_velocity)
            if report.get('prescribed_body_constraint_diagnostic',{}).get('reset_body_every_step',True):
                robot.write_joint_state_to_sim(requested_body,requested_velocity,joint_ids=body)
            robot.set_joint_position_target(requested_body,joint_ids=body);robot.set_joint_position_target(requested_targets,joint_ids=fingers)
            last_targets=requested_targets.clone()
            env.scene.write_data_to_sim()
            env.sim.physics_sim_view.update_articulations_kinematic()
            report['articulation_kinematics_flushed_before_step']=True
            env.sim.step(render=False);env.scene.update(dt=dt)
        times=np.array([f['time'] for f in frames]);poses=np.stack([f['object_pose_wxyz'] for f in frames]);qposes=np.stack([f['qpos'] for f in frames]);torques=np.stack([f['finger_torque'] for f in frames])
        if report.get('prescribed_body_constraint_diagnostic'):
            measured=report['prescribed_body_constraint_diagnostic']
            measured['maximum_body_joint_displacement_rad']=float(abs(qposes[:,:,7:36]-episode_body.cpu().numpy()[None]).max())
            measured['maximum_root_translation_displacement_m']=float(np.linalg.norm(qposes[:,:,:3]-(episode_root[:,:3]-env.scene.env_origins).cpu().numpy()[None],axis=-1).max())
            measured['root_and_body_lock_verified']=bool(measured['maximum_body_joint_displacement_rad']<1.e-4 and measured['maximum_root_translation_displacement_m']<1.e-4)
        free=times>=.2;expected=np.stack([f['expected_object'] for f in frames])
        error=np.linalg.norm(poses[:,:,:3]-expected[:,:,:3],axis=-1)
        angle=2*np.arccos(np.clip(abs((poses[:,:,3:]*expected[:,:,3:]).sum(-1)),0.,1.))
        drop=np.maximum(0.,(expected[free,:,2]-poses[free,:,2]).max(0))
        score=error[free].mean(0)+2*drop+(.1 if robust else .03)*angle[free].mean(0)
        normal=np.linalg.norm(np.stack([f['object_hand_contact_force'] for f in frames]),axis=-1)
        contact_fraction=np.ones(n)
        for clip,ids in enumerate(groups):
            contact=np.ones((int(free.sum()),len(ids)),dtype=bool)
            for side in env.motion_lib.manifest['clips'][clip]['active_hands']:
                parts=[j for j,name in enumerate(report['object_contact_filter_bodies']) if name.startswith(side+'_')]
                contact &= normal[free][:,ids][:,:,parts].sum(-1)>.1
            contact_fraction[ids]=contact.mean(0)
        score+=.1*(1-contact_fraction)
        # Retention alone can reward a grip that tunnels through a thin rail.
        # Screen sampled settled native poses against the calibrated hand/object
        # geometry. Final full-motion validation remains much denser and retains
        # every room/body collider; this is only an isolated hypothesis screen.
        hand_depth=np.zeros(n);self_depth=np.zeros(n);sample=np.unique(np.linspace(np.flatnonzero(free)[0],len(times)-1,10,dtype=int))
        for clip,ids in enumerate(groups):
            model=collision_models[clip]
            for eid in ids:
                for frame in sample:
                    model.pose(qposes[frame,eid],poses[frame,eid],names)
                    hits=[h['depth_m'] for h in model.collisions() if h['category']=='object_robot' and any('_hand_' in b or b.endswith('_wrist_yaw_link') for b in h['bodies'])]
                    hand_depth[eid]=max(hand_depth[eid],max(hits,default=0.))
                    self_depth[eid]=max(self_depth[eid],max([h['depth_m'] for h in model.collisions() if h['category']=='robot_robot' and any('_hand_' in b for b in h['bodies'])],default=0.))
        loaded_hand_depth=hand_depth.copy();loaded_self_depth=self_depth.copy();sdk_depth=np.zeros(n);sdk_loaded_depth=np.zeros(n)
        if acquisition is not None:
            sdk_samples=np.maximum(0.,-np.stack([f['native_contact_min_separation'] for f in frames]))
            sdk_depth=sdk_samples.max(axis=(0,2));sdk_loaded_depth=sdk_samples[free].max(axis=(0,2))
            # Check the complete acquired path at the native 200 Hz, not just
            # settled hold samples. Donor room/body clearance remains separate.
            for clip in selected:
                model=collision_models[clip]
                for eid in groups[clip]:
                    report['progress']=dict(stage='dense_acquisition_geometry',round=iteration,clip=clip+1,env_id=int(eid),samples=len(times),updated_unix=time.time());save()
                    for frame in range(len(times)):
                        model.pose(qposes[frame,eid],poses[frame,eid],names)
                        for hit in model.collisions():
                            if hit['category']=='object_robot' and any('_hand_' in b or b.endswith('_wrist_yaw_link') for b in hit['bodies']):hand_depth[eid]=max(hand_depth[eid],hit['depth_m'])
                            if hit['category']=='robot_robot' and all('_hand_' in b or b.endswith('_wrist_yaw_link') for b in hit['bodies']):self_depth[eid]=max(self_depth[eid],hit['depth_m'])
            score+=100*np.maximum(sdk_depth-.003,0.)
        score+=100*np.maximum(hand_depth-.003,0.)
        score+=100*np.maximum(self_depth-.001,0.)
        def store(path,eid):
            extra={k:np.stack([f[k][eid] for f in frames]) for k in ['native_link_position','native_link_quaternion_wxyz']} if incumbent_only or acquisition is not None or report.get('prescribed_body_constraint_diagnostic') else {}
            if acquisition is not None:extra.update({k:np.stack([f[k][eid] for f in frames]) for k in ['body_target','finger_command_reference','finger_target_applied','native_contact_min_separation','native_contact_point_world','native_contact_normal_world','native_contact_valid']})
            extra.update({k:np.stack([f[k][eid] for f in frames]) for k in ['object_velocity','object_total_contact_force','object_hand_contact_force']})
            endpoint=acquisition.base_targets[eid] if acquisition is not None else targets[eid]
            np.savez(path,time=times,qpos=qposes[:,eid],object_pose_wxyz=poses[:,eid],expected_object_pose_wxyz=expected[:,eid],finger_torque=torques[:,eid],finger_target=endpoint.cpu().numpy(),joint_names=np.array(names),**extra)
            return dict(data=path.name,data_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if geometry:score+=np.array([0. if g.get('isolated_hand_geometry_valid',g['valid']) else 1000.+g.get('isolated_hand_penetration_m',g['initial_penetration_m'])*1000 for g in geometry])
        for clip,ids in enumerate(groups):
            ordered=ids[np.argsort(score[ids])];elite=profiles[ordered[:3]]
            means[clip]=.4*means[clip]+.6*elite.mean(0);std[clip]=np.maximum(.002 if motor_mode else .02,.6*std[clip]+.4*elite.std(0))
            for eid in ids:
                row=dict(clip=env.motion_lib.manifest['clips'][clip]['clip'],round=iteration,env_id=int(eid),parameters=profiles[eid].tolist(),parameter_units=['rad']*14 if motor_mode else ['rad']*8+(['m']*3+['rad'] if planner else [])+(['index'] if planner is not None and planner.pools is not None else []),cost=float(score[eid]),
                    maximum_object_drop_m=float(drop[eid]),mean_object_error_m=float(error[free,eid].mean()),maximum_object_error_m=float(error[free,eid].max()),mean_orientation_error_rad=float(angle[free,eid].mean()),
                    peak_finger_torque_Nm=float(abs(torques[:,eid]).max()),required_hand_contact_fraction=float(contact_fraction[eid]),required_hand_contact_screen_passed=bool(contact_fraction[eid]>=.98),
                    maximum_sampled_loaded_hand_penetration_m=float(loaded_hand_depth[eid]),maximum_sampled_hand_self_penetration_m=float(loaded_self_depth[eid]),hand_geometry_screen_passed=bool(hand_depth[eid]<=.003 and self_depth[eid]<=.001),hand_geometry_screen_scope='Entire isolated acquisition at 200 Hz' if acquisition is not None else 'Ten native pose samples including disturbance when enabled; not a continuous contact or full-motion certificate',
                    retained_fraction=float(((error[free,eid]<(.01 if robust else .015))&(angle[free,eid]<(.08 if robust else .25))).mean()))
                if acquisition is not None:row.update(native_acquisition_initialized_open=acquisition.spec.get('initialization','open')=='open',maximum_native_hand_object_penetration_m=float(sdk_depth[eid]),maximum_native_loaded_hand_object_penetration_m=float(sdk_loaded_depth[eid]),maximum_dense_acquisition_hand_penetration_m=float(hand_depth[eid]),maximum_dense_acquisition_hand_self_penetration_m=float(self_depth[eid]),native_acquisition_hand_screen_passed=bool(sdk_depth[eid]<=.003 and hand_depth[eid]<=.003 and self_depth[eid]<=.001),acquisition_controls_source=acquisition.spec,full_pickup_validated=False)
                report['search_history'].append(row)
                if geometry:row['geometry']=geometry[eid]
                if acquisition is not None and clip in selected:
                    path=output/f"{row['clip']}_acquisition_env{eid}.npz"
                    report.setdefault('acquisition_cases',[]).append(dict(row,**store(path,eid)))
                if iteration==0 and clip in selected and geometry and geometry[eid].get('synthetic_loaded_contact_hypothesis'):
                    path=output/f"{row['clip']}_hypothesis_r0_env{eid}.npz"
                    report.setdefault('archived_hypotheses',[]).append(dict(row,**store(path,eid)))
                if (iteration==0 and eid==ids[0]) or best[clip] is None or score[eid]<best[clip]['cost']:
                    label='baseline' if iteration==0 and eid==ids[0] else 'best'
                    path=output/f"{row['clip']}_{label}.npz"
                    entry=dict(row,**store(path,eid))
                    if label=='baseline':baseline[clip]=entry
                    if best[clip] is None or entry['cost']<best[clip]['cost']:
                        # Keep an immutable dedicated best file even when the baseline wins.
                        bestpath=output/f"{row['clip']}_best.npz"
                        if bestpath!=path:bestpath.write_bytes(path.read_bytes())
                        best[clip]=dict(entry,data=bestpath.name,data_sha256=hashlib.sha256(bestpath.read_bytes()).hexdigest())
            print('NATIVE_SEARCH',iteration,clip+1,'best_drop_mm',round(best[clip]['maximum_object_drop_m']*1000,3),'retained',best[clip]['retained_fraction'],flush=True)
            if not motor_mode and planner is not None and planner.pools is not None and planner.pools[clip][0].get('measured_native_incumbent') and best[clip]['retained_fraction']>=.95 and best[clip]['hand_geometry_screen_passed']:
                means[clip]=np.array(best[clip]['parameters']);std[clip,12]=.15;std[clip,8:12]=np.minimum(std[clip,8:12],[.006,.006,.006,.1])
        report['cases']=best;report['baseline_cases']=baseline;save()
        screen=document.get('static_fixture_provenance',{}).get('screen_clip')
        if screen and proposals and not robust:
            selected=next(c for c in best if c['clip']==screen)
            if selected['retained_fraction']>=.95 and selected['hand_geometry_screen_passed'] and selected['maximum_object_drop_m']<.01:
                report['early_screen_complete']=dict(clip=screen,round=iteration,scope='Isolated physical-grip hypothesis qualified; full trajectory still unvalidated');break
    report['search_complete']=True;report['progress']=dict(stage='search_complete',updated_unix=time.time());save()
