"""Prepare an isolated, open-hand acquisition experiment from an attributed grip.

The held pose is a target hypothesis, never a retention/acquisition certificate.
Initialize open physical fingers once, move prescribed arms toward the grip and
let native finger actuation/contact form a new grasp. A temporary support is
removed after acquisition. Final full-scene pickup qualification stays separate.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest
from .grip_initialization import read,fit_contact_scale
from .grasp_approach import open_preshape


def smooth(x):
    x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))


def independent_pregrasp(model,held,obj,names,deltas):
    """Preserve wrist goals exactly; expand proximal support only after failure."""
    try:
        q,errors=fit_contact_scale(model,held.copy(),obj,names,deltas)
        return q,errors,None,dict(method='Independent arm-only Cartesian wrist approach')
    except AssertionError as first:
        try:q,errors=fit_contact_scale(model,held.copy(),obj,names,deltas,waist_bound_rad=.18)
        except AssertionError as second:raise AssertionError(dict(arm_only=str(first),bounded_waist_and_arms=str(second))) from second
        return q,errors,.18,dict(method='Independent Cartesian wrist approach, bounded waist after strict arm-only failure',arm_only_failure=str(first),waist_axis_bound_rad=.18,task_body_not_transferred=True)


def pregrasp(model,held,obj,names,side):
    model.pose(held,obj,names,collisions=False)
    b=model.m.body(side+'_wrist_yaw_link').id
    outward=model.R@(model.d.xpos[b]-model.d.xipos[model.obj]);outward/=np.linalg.norm(outward)
    # A nearest-to-loaded preshape can remain deeply curled. Establish an
    # extended-finger branch explicitly before reusing any loaded aperture.
    from .native_hand_bounds import planning_bounds
    selected=[j for j,n in enumerate(names[29:]) if n.startswith(side+'_')]
    seed=held.copy();bounds=planning_bounds(model,[names[29+j] for j in selected]).copy()
    for k,j in enumerate(selected):
        if names[29+j].endswith('thumb_0_joint'):
            center=held[36+j];bounds[k]=[max(bounds[k,0],center-.04),min(bounds[k,1],center+.04)]
        else:
            seed[36+j]=np.clip(0.,*bounds[k]);bounds[k]=[max(bounds[k,0],-.25),min(bounds[k,1],.25)]
    attempts=[]
    for kind,direction,distances in [
        ('radial',outward,[0.,.003,.006,.009,.012,.015]),
        ('above_diagonal',(outward+np.array([0.,0.,1.]))/np.linalg.norm(outward+np.array([0.,0.,1.])),[.015,.03,.045,.06]),
        ('above',np.array([0.,0.,1.]),[.015,.03,.045,.06,.09,.12])]:
        for distance in distances:
            q=seed.astype(float).copy();delta=distance*direction;q[:3]+=delta
            aperture,evidence=open_preshape(model,q,obj,names,side,direction=direction,open_joint_bounds=bounds)
            attempts.append(dict(kind=kind,preshape='Extended fingers, retained thumb opposition; flexion limited to 0.25 rad',offset_world_m=delta.tolist(),**evidence))
            if evidence['feasible']:return aperture,delta,dict(selected=attempts[-1],attempts=attempts)
    raise ValueError('No clear initial open preshape: '+side)


def closed_control(source,output):
    """Match the acquisition fixture exactly, changing only initial acquisition."""
    bundle=json.loads(source.read_text());spec=bundle['grasp_acquisition_trajectory'];bank=Path(spec['path']);assert digest(bank)==spec['sha256']
    refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());clip=next(c for c in manifest['clips'] if c['clip']==spec['clip'])
    reference=refs/clip['reference'];assert digest(reference)==clip['reference_sha256']
    with np.load(bank) as z:data={k:z[k].copy() for k in z.files}
    with np.load(reference) as z:physical=z['finger_physical_joint_positions'][0].copy()
    count=len(data['time']);root=data['root_pose_wxyz'][-1].copy();body=data['body_joint_positions'][-1].copy();motor=data['finger_command_positions'][0,-1].copy()
    data.update(root_pose_wxyz=np.tile(root,(count,1)),root_velocity_world=np.zeros((count,6)),body_joint_positions=np.tile(body,(count,1)),body_joint_velocities=np.zeros((count,29)),physical_initial_qpos=np.r_[root,body,physical],finger_command_positions=np.tile(motor,(8,count,1)))
    output.mkdir(parents=True,exist_ok=False);path=output/'acquisition.npz';np.savez(path,**data)
    bundle['grasp_acquisition_trajectory']=dict(clip=spec['clip'],path=str(path.resolve()),sha256=digest(path),initialization='closed_retention_control')
    (output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    (output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,method='Closed initialization retention control; not an acquisition witness',source_assets_sha256=digest(source),source_bank_sha256=digest(bank),same_native_fixture=True,only_approach_and_initial_fingers_changed=True),indent=2))
    print('CLOSED_ACQUISITION_CONTROL_READY',spec['clip'],flush=True)


def normal_relief(data,record,report,bundle):
    """Temporary contact-normal wrist displacement; the settled grip is fixed."""
    with np.load(record) as z:
        depth=np.maximum(0.,-z['native_contact_min_separation']);frame,column=np.unravel_index(depth.argmax(),depth.shape)
        part=report['object_contact_filter_bodies'][column];side=part.split('_')[0];q=z['qpos'][frame].copy();obj=z['object_pose_wxyz'][frame].copy();peak=float(z['time'][frame])+float(bundle['grasp_acquisition_settle_seconds'])
    refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());clip=next(c for c in manifest['clips'] if c['clip']==bundle['grasp_acquisition_trajectory']['clip']);model=RegisteredModel(refs,clip);names=data['joint_names'].tolist()
    model.pose(q,obj,names,collisions=False);geoms=[g for group in model.hands[side].values() for g in group if model.m.body(model.m.geom_bodyid[g]).name==part]
    assert geoms and .15<peak<1.35
    witness=model.gaps(np.unique(geoms));assert witness['witness_world'] is not None and abs(witness['gap_m'])>1e-8
    points=np.array(witness['witness_world']);direction=(points[0]-points[1])/witness['gap_m'];direction/=np.linalg.norm(direction)
    held=np.r_[data['root_pose_wxyz'][-1],data['body_joint_positions'][-1],data['physical_initial_qpos'][36:]];obj=data['object_pose_wxyz'];t=data['time'];start=max(.1,peak-.25);end=min(1.5,peak+.3)
    weight=smooth((t-start)/(peak-start))*(1-smooth((t-peak)/(end-peak)))
    path=[];errors=[];warm=held.copy();waist=None
    # Keep both wrist targets explicit when allowing a proximal waist solution.
    for u in weight:
        deltas={s:(.004*u*direction if s==side else np.zeros(3)) for s in clip['active_hands']}
        try:pose,error=fit_contact_scale(model,held,obj,names,deltas,waist_bound_rad=waist,initial_guess=warm)
        except AssertionError:
            waist=.18;pose,error=fit_contact_scale(model,held,obj,names,deltas,waist_bound_rad=waist,initial_guess=warm)
        path.append(pose[7:36]);errors.extend(error);warm=pose
    body=np.array(path);data['body_joint_positions']=body;data['body_joint_velocities']=np.gradient(body,t,axis=0)
    np.testing.assert_allclose(body[[0,-1]],np.tile(held[7:36],(2,1)),atol=1e-9)
    return dict(method=normal_relief.__doc__,source_part=part,source_frame=int(frame),source_native_depth_m=float(depth[frame,column]),source_geometry_witness=witness,direction_world=direction.tolist(),maximum_translation_m=.004,window_s=[start,peak,end],waist_axis_bound_rad=waist,maximum_wrist_error_m=max(v['position_m'] for v in errors),maximum_body_step_rad=float(abs(np.diff(body,axis=0)).max()),root_unchanged=True,object_not_prescribed=True,settled_grip_unchanged=True)


def refine_closure(source,case_data,output,mode='order'):
    """Separate proximal insertion from distal wrapping, keeping the loaded drive."""
    assert mode in ['order','preload','contact-opening','timing','wrist-relief','normal-relief','seating-relief'];preload=mode=='preload';opening=mode=='contact-opening';timing=mode in ['timing','wrist-relief','normal-relief']
    report=json.loads(source.read_text());assert report['complete'] and report['search_complete']
    case=next(c for c in report['acquisition_cases'] if c['data']==case_data)
    record=source.parent/case_data;assert digest(record)==case['data_sha256']
    assets=Path(report['assets_path']);assert digest(assets)==report['assets_sha256']
    bundle=json.loads(assets.read_text());spec=bundle['grasp_acquisition_trajectory']
    assert spec.get('initialization','open')=='open'
    bank=Path(spec['path']);assert digest(bank)==spec['sha256']
    with np.load(bank) as z:data={k:z[k].copy() for k in z.files}
    with np.load(record) as z:
        np.testing.assert_array_equal(z['joint_names'],data['joint_names'])
        endpoint=z['finger_target_applied'][-1].copy()
        if opening or mode=='seating-relief':
            depth=np.maximum(0.,-z['native_contact_min_separation'])
            part=report['object_contact_filter_bodies'][int(depth.max(axis=0).argmax())]
            assert any('_hand_'+d+'_' in part for d in ['index','middle']),part
            opening_joint=part.replace('_link','_joint')
        if mode=='seating-relief':
            native_time=z['time'].copy()+bundle['grasp_acquisition_settle_seconds']
            native_reference=z['finger_command_reference'].copy()
            peak_seconds=float(native_time[depth.max(axis=1).argmax()])
        if preload:
            # Preserve one actual loaded pose, not a median configuration that
            # was never observed. Its preload is a proposal, not a force bound.
            depth=np.maximum(0.,-z['native_contact_min_separation']).max(axis=1)
            valid=(z['time']>=.5)&(depth<=.0025)
            manifest=json.loads((Path(bundle['reference_dir'])/'manifest.json').read_text());clip=next(c for c in manifest['clips'] if c['clip']==case['clip'])
            force=np.linalg.norm(z['object_hand_contact_force'],axis=-1)
            for side in clip['active_hands']:
                ids=[j for j,n in enumerate(report['object_contact_filter_bodies']) if n.startswith(side+'_')]
                assert ids;valid&=force[:,ids].sum(axis=1)>.1
            valid&=np.linalg.norm(z['object_pose_wxyz'][:,:3]-z['expected_object_pose_wxyz'][:,:3],axis=1)<.03
            assert valid.any(),'No loaded state below the unchanged geometry budget'
            speed=np.linalg.norm(z['object_velocity'][:,:3],axis=1)+.03*np.linalg.norm(z['object_velocity'][:,3:],axis=1)
            index=int(np.argmin(np.where(valid,speed,np.inf)));loaded=z['qpos'][index,36:].copy()
            observed=dict(frame=index,time_s=float(z['time'][index]),native_hand_depth_m=float(depth[index]),physical_fingers_rad=loaded.tolist())
    initial=data['physical_initial_qpos'][36:].copy();time=data['time'];names=data['joint_names'][29:].tolist()
    # Include the original timing alongside changes in the order of proximal
    # flexion and distal wrapping. All eight keep the same final drive.
    recipes=[((.8,1.3),(.8,1.3)),((.2,.9),(.7,1.3)),((.2,.9),(1.,1.4)),((.6,1.1),(.9,1.4)),((.7,1.3),(.2,.9)),((1.,1.4),(.2,.9)),((.2,1.4),(.2,1.4)),((.4,1.1),(.8,1.4))]
    if timing:recipes=[(interval,interval) for interval in [(.8,1.3),(.6,1.3),(.4,1.3),(.2,1.3),(0.,1.3),(0.,1.5),(.2,1.5),(.4,1.5)]]
    commands=[]
    caps=[0.,.02,.04,.06,.08,.12,.16,.24];fractions=[0.,.025,.05,.1,.15,.25,.4,.6]
    for k,(proximal,distal) in enumerate(recipes):
        goal=loaded+np.clip(endpoint-loaded,-caps[k],caps[k]) if preload else endpoint
        if opening:
            goal=endpoint.copy();column=names.index(opening_joint);goal[column]=(1-fractions[k])*endpoint[column]+fractions[k]*initial[column]
        if preload or opening:proximal=distal=(.8,1.3)
        value=np.tile(initial,(len(time),1))
        for j,name in enumerate(names):
            interval=proximal if any(d+'_0_joint' in name for d in ['index','middle']) else distal if any(d+'_1_joint' in name for d in ['index','middle']) else (.8,1.3)
            if timing:interval=proximal
            u=smooth((time-interval[0])/(interval[1]-interval[0]));value[:,j]=(1-u)*initial[j]+u*goal[j]
        commands.append(value)
    data['finger_command_positions']=np.array(commands)
    seating=None
    if mode=='seating-relief':
        from .contact_seating_relief import propose
        reference=np.column_stack([np.interp(time,native_time,native_reference[:,j]) for j in range(14)])
        data['finger_command_positions'],seating=propose(time,reference,peak_seconds,names.index(opening_joint),initial)
        seating.update(joint=opening_joint,source_requested_commands=True,source_contact_peak_seconds=peak_seconds)
    relief=normal_relief(data,record,report,bundle) if mode=='normal-relief' else None
    if mode=='wrist-relief':
        # Isolated hand-pair translation only, never a task root correction.
        # Lift during seating rather than pressing curled fingers into a prop
        # constrained by its temporary support. The object stays freely solved.
        roots=data['root_pose_wxyz'].copy();assert roots.shape==(301,7)
        roots[:,2]+=.003*smooth((time-.65)/.5);data['root_pose_wxyz']=roots
        data['root_velocity_world']=np.c_[np.gradient(roots[:,:3],time,axis=0),np.zeros((len(time),3))]
    output.mkdir(parents=True,exist_ok=False);path=output/'acquisition.npz';np.savez(path,**data)
    bundle['grasp_acquisition_trajectory']=dict(clip=spec['clip'],path=str(path.resolve()),sha256=digest(path))
    (output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    (output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,mode=mode,method='Bounded motor-minus-measured-physical posture proposal; not force control' if preload else 'Open the measured worst-contact finger coordinate toward its clear initial preshape; preserve every other endpoint drive' if opening else normal_relief.__doc__ if relief else 'Whole-hand closure timing with fixed endpoint; isolated wrist pair rises 3 mm during seating' if mode=='wrist-relief' else 'Whole-hand closure timing with fixed endpoint' if timing else refine_closure.__doc__,source_native_report_sha256=digest(source),source_state_sha256=digest(record),source_assets_sha256=digest(assets),absolute_endpoint_from_last_applied_command=not(preload or opening),body_root_object_and_initial_physical_pose_unchanged=mode not in ['wrist-relief','normal-relief'],contact_normal_relief=relief,isolated_wrist_pair_translation_m=[0.,0.,.003] if mode=='wrist-relief' else None,task_body_and_root_not_transferable=True,object_not_prescribed=True,closure_intervals_s=[((.8,1.3),(.8,1.3))]*8 if preload or opening else recipes,preload_caps_rad=caps if preload else None,observed_loaded_state=observed if preload else None,opened_joint=opening_joint if opening else None,opening_fractions=fractions if opening else None),indent=2))
    if seating:
        summary=json.loads((output/'report.json').read_text());summary.update(method=seating['method'],seating_relief=seating,closure_intervals_s=None,absolute_endpoint_from_last_applied_command=False)
        (output/'report.json').write_text(json.dumps(summary,indent=2))
    print('SEQUENTIAL_CLOSURE_READY',spec['clip'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--grip',type=Path);g.add_argument('--closed-control-of',type=Path);g.add_argument('--refine-closure-of',type=Path,help='Completed native acquisition report')
    p.add_argument('--case-data',help='Exact native acquisition trace for closure refinement')
    p.add_argument('--refinement',choices=['order','preload','contact-opening','timing','wrist-relief','normal-relief','seating-relief'],default='order',help='Diagnostic proposal family; no physics or task qualification changes')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.closed_control_of:return closed_control(a.closed_control_of,a.output)
    if a.refine_closure_of:
        assert a.case_data;return refine_closure(a.refine_closure_of,a.case_data,a.output,mode=a.refinement)
    packet=json.loads(a.grip.read_text())
    native=Path(packet['source_native_report']);assert digest(native)==packet['source_native_report_sha256']
    original=json.loads(native.read_text());assert original['complete'] and not original.get('prescribed_body_constraint_diagnostic')
    assets=Path(original['assets_path']);assert digest(assets)==original['assets_sha256']
    bundle=json.loads(assets.read_text());refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text())
    clip=next(c for c in manifest['clips'] if c['clip']==packet['clip']);model=RegisteredModel(refs,clip)
    _,_,_,names=model.load();doc,_,held,obj,physical,motor=read(a.grip,names,clip['clip'])
    held=held.astype(float);obj=obj.astype(float)
    # A task-grounded packet must be elevated as a complete isolated pair.
    # Otherwise the global fall-catch floor could masquerade as a valid hold.
    model.pose(held,obj,names,collisions=False)
    source_floor=min(float(model.vertices(g)[:,2].min()) for g in model.object_geoms)
    elevation=max(0.,.5-source_floor)
    before={s:model.gaps(np.unique(np.concatenate(list(model.hands[s].values()))))['gap_m'] for s in clip['active_hands']}
    held[2]+=elevation;obj[2]+=elevation;model.pose(held,obj,names,collisions=False)
    for side,value in before.items():
        gap=model.gaps(np.unique(np.concatenate(list(model.hands[side].values()))))['gap_m']
        np.testing.assert_allclose(gap,value,atol=1e-7,rtol=0.)
    isolated_elevation=dict(world_z_translation_m=elevation,source_object_bottom_world_m=source_floor,target_object_bottom_world_m=source_floor+elevation,complete_pair_translated=True,hand_object_distances_preserved=True,task_reference_not_changed=True)
    opened=physical.copy();deltas={};presets={}
    for side in clip['active_hands']:
        aperture,delta,evidence=pregrasp(model,held,obj,names,side)
        cols=np.array([j for j,n in enumerate(names[29:]) if n.startswith(side+'_')])
        opened[cols]=aperture[cols];deltas[side]=delta;presets[side]=evidence
    root_escalation=None;waist_bound=None;approach_fit=None
    try:beginning,ik,waist_bound,approach_fit=independent_pregrasp(model,held,obj,names,deltas)
    except AssertionError as error:
        # This is an isolated wrist-pair experiment, not a supported G1 pose.
        # A common vertical approach avoids inventing an arm solution outside
        # its range. Transfer only its later hand/object evidence to the task.
        attempts=[];found=False
        for distance in [.03,.045,.06,.09,.12,.18,.24]:
            probe=held.copy();probe[:3]+=np.array([0.,0.,distance]);candidate=physical.copy();checks={}
            for side in clip['active_hands']:
                aperture,check=open_preshape(model,probe,obj,names,side,direction=np.array([0.,0.,1.]))
                cols=np.array([j for j,n in enumerate(names[29:]) if n.startswith(side+'_')]);candidate[cols]=aperture[cols];checks[side]=check
            attempts.append(dict(common_upward_translation_m=distance,hand_checks=checks))
            if all(v['feasible'] for v in checks.values()):
                beginning=probe;opened=candidate;presets={side:dict(selected=checks[side],common_upward_translation_m=distance) for side in checks}
                root_escalation=dict(method='Isolated common wrist-pair vertical approach after arm-only IK failure; not a task root/foot correction',arm_only_failure=str(error),initial_world_translation_m=[0.,0.,distance],attempts=attempts,donor_root_and_body_must_not_be_transferred=True)
                ik=[];found=True;break
        if not found:raise ValueError('No clear open wrist-pair initial pose: '+str(attempts))
    beginning[36:]=opened;model.pose(beginning,obj,names)
    initial_gaps={s:model.gaps(np.unique(np.concatenate(list(model.hands[s].values())))) for s in clip['active_hands']}
    assert all(v['gap_m']>.001 for v in initial_gaps.values()),'Arm IK destroyed the clear initial aperture'
    self_contacts=[h for h in model.collisions() if h['category']=='robot_robot' and all(any(b.startswith(s+'_hand_') or b in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in clip['active_hands']) for b in h['bodies'])]
    assert max([h['depth_m'] for h in self_contacts]+[0.])<=1.e-6
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';outrefs.mkdir()
    new=copy.deepcopy(manifest)
    for c in new['clips']:
        source=refs/c['reference'];dest=outrefs/c['reference']
        if c['clip']!=clip['clip']:dest.symlink_to(source.resolve());continue
        with np.load(source) as z:data={k:z[k].copy() for k in z.files}
        count=len(data['time'])
        data.update(root_pose_wxyz=np.tile(held[:7],(count,1)),body_joint_positions=np.tile(held[7:36],(count,1)),
            finger_joint_positions=np.tile(motor,(count,1)),finger_physical_joint_positions=np.tile(physical,(count,1)),object_pose_wxyz=np.tile(obj,(count,1)))
        if 'finger_velocity_feedforward_rad' in data:data['finger_velocity_feedforward_rad']=np.zeros_like(data['finger_velocity_feedforward_rad'])
        if c.get('finger_motor_reference'):c['superseded_static_motor_metadata']=c.pop('finger_motor_reference')
        c['native_grip_command_packet']=dict(path=str(a.grip.resolve()),sha256=digest(a.grip),absolute_commands_measured=True)
        np.savez(dest,**data);c['reference_sha256']=digest(dest)
        c['static_acquisition_hypothesis']=dict(source_grip_sha256=digest(a.grip),not_a_task_motion=True)
    new.update(status='Isolated open-hand acquisition fixture, not a task trajectory',training_started=False)
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2))
    elapsed=np.arange(301)/200.;approach=smooth((elapsed-.1)/.9)
    body=(1-approach[:,None])*beginning[None,7:36]+approach[:,None]*held[None,7:36]
    path_errors=[]
    if root_escalation is None:
        # Joint interpolation does not preserve a collision-aware wrist path.
        # Fit each native-time wrist target, warm-starting the previous pose.
        q=beginning.copy();previous=None
        for i,u in enumerate(approach):
            if previous is None or u!=previous:
                q,errors=fit_contact_scale(model,held,obj,names,{s:(1-u)*d for s,d in deltas.items()},waist_bound_rad=waist_bound,initial_guess=q)
                path_errors.extend(errors);previous=u
            body[i]=q[7:36]
    roots=np.tile(held[:7],(len(elapsed),1));roots[:,:3]=(1-approach[:,None])*beginning[None,:3]+approach[:,None]*held[None,:3]
    root_velocity=np.c_[np.gradient(roots[:,:3],elapsed,axis=0),np.zeros((len(elapsed),3))]
    recipes=[(start,start,fraction) for start in [.2,.8] for fraction in [0.,.25,.5,.75]]
    from .native_hand_bounds import planning_bounds
    motor_limits=planning_bounds(model,names[29:]);recipe_evidence=[]
    commands=[]
    for left,right,fraction in recipes:
        endpoint=motor.copy()
        for j,name in enumerate(names[29:]):
            if any(name.startswith(side+'_hand_') for side in clip['active_hands']) and any(d in name for d in ['index','middle']):
                closing=motor_limits[j,0 if name.startswith('left_') else 1]
                endpoint[j]=(1-fraction)*endpoint[j]+fraction*closing
        values=np.tile(opened,(len(elapsed),1))
        for side,start in [('left',left),('right',right)]:
            if side not in clip['active_hands']:continue
            cols=np.array([j for j,n in enumerate(names[29:]) if n.startswith(side+'_')]);u=smooth((elapsed-start)/(1.3-start))
            values[:,cols]=(1-u[:,None])*opened[cols]+u[:,None]*endpoint[cols]
        commands.append(values)
        recipe_evidence.append(dict(closure_start_s=[left,right],additional_closing_fraction=fraction,absolute_motor_endpoint_rad=endpoint.tolist()))
    bank=a.output/'acquisition.npz'
    np.savez(bank,time=elapsed,body_joint_positions=body,body_joint_velocities=np.gradient(body,elapsed,axis=0),
        finger_command_positions=np.array(commands),physical_initial_qpos=beginning,root_pose_wxyz=roots,root_velocity_world=root_velocity,object_pose_wxyz=obj,joint_names=np.array(names))
    for key in list(bundle):
        if key.startswith('grasp_'):bundle.pop(key)
    bundle.pop('full_pickup_validation',None)
    bundle['isolated_fixture_not_eligible_for_training']=True
    bundle.update(reference_dir=str(outrefs.resolve()),grasp_acquisition_settle_seconds=1.5,
        grasp_acquisition_trajectory=dict(clip=clip['clip'],path=str(bank.resolve()),sha256=digest(bank)),
        static_fixture_provenance=dict(screen_clip=clip['clip'],method=__doc__,source_native_report_sha256=digest(native),source_grip_sha256=digest(a.grip)))
    (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    report=dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,clip=clip['clip'],
        source_native_report_sha256=digest(native),source_grip_sha256=digest(a.grip),source_assets_sha256=digest(assets),
        acquisition_sha256=digest(bank),isolated_elevation=isolated_elevation,isolated_root_escalation=root_escalation,independent_wrist_approach=approach_fit,initial_open_preshape=presets,initial_hand_gaps=initial_gaps,initial_arm_ik=ik,
        cartesian_path_fit=dict(native_hz=200,maximum_position_error_m=max([v['position_m'] for v in path_errors]+[0.]),maximum_orientation_error_rad=max([v['orientation_rad'] for v in path_errors]+[0.]),maximum_body_step_rad=float(abs(np.diff(body,axis=0)).max()),maximum_body_velocity_rad_s=float(abs(np.gradient(body,elapsed,axis=0)).max()),root_fixed=root_escalation is None,not_a_whole_body_support_certificate=True),
        command_recipes=recipe_evidence,approach_interval_seconds=[.1,1.],closure_end_seconds=1.3,support_removed_seconds=1.5,
        fingers_prescribed_only_at_initialization=True,requires_complete_scene_free_object_pickup=True)
    (a.output/'report.json').write_text(json.dumps(report,indent=2));print('NATIVE_ACQUISITION_READY',clip['clip'],flush=True)


if __name__=='__main__':main()
