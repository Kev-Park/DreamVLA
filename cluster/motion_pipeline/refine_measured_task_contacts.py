"""Small overlapping arm windows around contacts in a complete native pickup.

Keep scene, independent object trajectory, root/legs and motor commands fixed.
Use the observed correlated body/finger/object error only as a local geometry
scenario, not as a new motion target. Preserve proximity of the measured loaded
pad on each hand while allowing unsafe wrist frames to move. New simulation and
synchronized source comparisons remain mandatory; this never approves training.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation,Slerp
from .reference_diagnostics import RegisteredModel,digest
from .polish_pickup_constraints import PolishProblem
from .constrained_pickup_refinement import ConstrainedPickupProblem
from .repair_reference_support import wrists
from .stance_lock import audit


class MeasuredTaskProblem(PolishProblem):
    window_pass_limit=3

    def scenario_contact_margin(self,a,b):
        bodies=[self.m.body(self.m.geom_bodyid[g]).name for g in (a,b)]
        hand=any(any(n.startswith(s+'_hand_') or n in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in self.model.clip['active_hands']) for n in bodies)
        if hand and 'object' in [self.model.kinds[a],self.model.kinds[b]]:return -.0015
        return super().scenario_contact_margin(a,b)
    def __init__(self,*args):
        super().__init__(*args)
        values=self.seed[:,self.indices]
        width=np.array([.04 if self.names[j-7].startswith('waist_') else .18 for j in self.indices])
        self.low=np.maximum(self.low,values-width);self.high=np.minimum(self.high,values+width)
        self.low[:,self.fingers]=values[:,self.fingers]-2e-9
        self.high[:,self.fingers]=values[:,self.fingers]+2e-9
        self.contact_templates=[];self.features={};self.plan_guess=None
        self.edit_first_frame=self.model.clip.get('measured_acquired_frame',self.model.clip['contact_interval'][0]+1)
        self.edit_last_frame=self.model.clip.get('measured_task_edit_last_frame',len(self.seed)-1)
        self.release=self.model.clip.get('contact_release_evidence',{}).get('finger_opening_interval_frames',[len(self.seed)])[0]
        self.pad_hold_first=self.model.clip.get('measured_pad_hold_first_frame',self.edit_first_frame)
        self.loaded=self.model.clip['measured_task_contacts']['load_bodies']

    def pair_controllable(self,a,b,i=None,u=0.):
        bodies=[self.m.body(self.m.geom_bodyid[g]).name for g in [a,b]]
        for side in self.model.clip['active_hands']:
            def hand(n):return n.startswith(side+'_hand_') or n in [side+'_wrist_yaw_link',side+'_rubber_hand']
            if all(hand(n) for n in bodies):return False
        return ConstrainedPickupProblem.pair_controllable(self,a,b,i,u)

    def add_dense(self,Q):return 0
    def contact_pairs(self,i):return []

    def gap_rows(self,Q,locations,pairs,first,last,jacobian=False):
        base=super().gap_rows(Q,locations,pairs,first,last,jacobian)
        rows=[];size=(last-first)*self.k
        for i,u in locations:
            if not max(self.edit_first_frame,self.pad_hold_first)<=i+u<self.release:continue
            if u:self.dense_pose(Q,i,u)
            else:self.model.pose(Q[i],self.objects[i],self.names,collisions=False)
            previous=self.tracking_clearance.apply(i,u)
            for bodyname in self.loaded:
                geoms=[g for g,k in enumerate(self.model.kinds) if k=='robot' and self.m.body(self.m.geom_bodyid[g]).name==bodyname and self.model.enabled(g)]
                objects=[g for g,k in enumerate(self.model.kinds) if k=='object' and self.model.enabled(g)]
                gap,a,b=min((mj.mj_geomDistance(self.m,self.d,a,b,10.,None),a,b) for a in geoms for b in objects)
                gap,grad=self.gap_gradient(a,b,distance_limit=10.)
                if jacobian:
                    row=np.zeros(size)
                    if first<=i<last:row[(i-first)*self.k:(i-first+1)*self.k]=-(1-u)*100*grad
                    if u and first<=i+1<last:row[(i+1-first)*self.k:(i+2-first)*self.k]=-u*100*grad
                    rows.append(row)
                else:rows.append(100*(.0015-gap))
            self.tracking_clearance.restore(previous)
        extra=np.array(rows).reshape(-1,size) if jacobian else np.array(rows)
        return np.vstack([base,extra]) if jacobian else np.r_[base,extra]


def main(problem_type=MeasuredTaskProblem):
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['candidate','probe','audit','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True)
    p.add_argument('--acquisition-anchor',type=float,help='Repair only the measured approach before a verified safe native grip; preserve the complete later candidate')
    a=p.parse_args()
    raw=json.loads((a.probe/'report.json').read_text());checked=json.loads(a.audit.read_text());assert raw['complete']
    from .refinement_evidence import carry_input
    prefix_only=a.acquisition_anchor is not None
    if prefix_only:
        assert not getattr(problem_type,'inverse_actuation',False)
        assert not getattr(problem_type,'editable_fingers',False) or getattr(problem_type,'freeze_body',False),'Prefix repair must isolate arms or fingers, never both'
        input_evidence=dict(source_task_screen_passed=checked['task_motion_screen_passed'],qualification_inherited=False,scope='Acquisition-prefix repair of one joint group only; safe anchor and exact source-prefix identity required. Later native states are excluded and no full-task result is inherited.')
    else:input_evidence=carry_input(checked)
    case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data];trace=a.probe/case['data']
    assert digest(trace)==case['data_sha256']==checked['raw_data_sha256']
    assert digest(a.probe/'report.json')==checked['raw_report_sha256']
    b=json.loads((a.candidate/'bundle.json').read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());c=next(v for v in manifest['clips'] if v['clip']==a.clip)
    if not prefix_only:assert c['reference_sha256']==case['reference_sha256'],'Native scenario must bind exactly to this reference'
    model=RegisteredModel(refs,c);t,_,O,names=model.load()
    with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
    if prefix_only:
        source_assets=Path(raw['assets_path']);assert digest(source_assets)==raw['assets_sha256']
        original=json.loads(source_assets.read_text());original_refs=Path(original['reference_dir'])
        assert digest(original_refs/'manifest.json')==raw['reference_manifest_sha256']
        oc=next(v for v in json.loads((original_refs/'manifest.json').read_text())['clips'] if v['clip']==a.clip)
        assert digest(original_refs/oc['reference'])==case['reference_sha256']==oc['reference_sha256']
        assert c['kinematic_calibration']==oc['kinematic_calibration'] and c['active_hands']==oc['active_hands'] and c['mass_kg']==oc['mass_kg']
        for field in ['room','object']:
            assert digest(next(v for v in b['clips'] if v['clip']==a.clip)[field])==digest(next(v for v in original['clips'] if v['clip']==a.clip)[field])
        from .refinement_evidence import identical_reference_prefix
        with np.load(original_refs/oc['reference']) as z:identical_reference_prefix(data,dict(z),a.acquisition_anchor)
        input_evidence.update(anchor_time_s=a.acquisition_anchor,source_reference_sha256=oc['reference_sha256'],candidate_reference_sha256=c['reference_sha256'],prefix_reference_arrays_bitwise_equal=True)
    Q=np.c_[data['root_pose_wxyz'],data['body_joint_positions'],data['finger_physical_joint_positions']]
    inverse_actuation=getattr(problem_type,'inverse_actuation',False);unsafe_time=None
    with np.load(trace) as z:
        rt=z['time'];actual=np.c_[np.stack([np.interp(t,rt,z['object_pose_wxyz'][:,j]) for j in range(3)],-1),Slerp(rt,Rotation.from_quat(z['object_pose_wxyz'][:,[4,5,6,3]]))(t).as_quat()[:,[3,0,1,2]]]
        physical=np.stack([np.interp(t,rt,z['qpos'][:,j]) for j in range(50)],-1)
        physical[:,3:7]=Slerp(rt,Rotation.from_quat(z['qpos'][:,[4,5,6,3]]))(t).as_quat()[:,[3,0,1,2]]
        if prefix_only:
            k=int(np.argmin(abs(rt-a.acquisition_anchor)));assert abs(rt[k]-a.acquisition_anchor)<1e-6
            f=np.linalg.norm(z['object_robot_force'][k],axis=-1)
            for side in c['active_hands']:assert f[[j for j,n in enumerate(raw['robot_contact_filter_bodies']) if n.startswith(side+'_hand_')]].sum()>.1
            hand=np.array([any(n.startswith(s+'_hand_') or n in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in c['active_hands']) for n in raw['robot_contact_filter_bodies']])
            depth=np.maximum(0.,-z['native_contact_min_separation'][k]);assert depth[hand].max()<=.003 and depth[~hand].max()<=.001
            assert z['object_environment_contact_force'][k,2]<.1*c['mass_kg']*9.81
            assert z['object_pose_wxyz'][k,2]-z['object_pose_wxyz'][0,2]>.02
            assert np.linalg.norm(z['object_pose_wxyz'][k,:3]-z['reference_object'][k,:3])<.05
            model.pose(z['qpos'][k],z['object_pose_wxyz'][k],names)
            overlap=max([0.]+[h['depth_m'] for h in model.collisions() if h['category']=='object_robot' and any('_hand_' in body or 'wrist' in body for body in h['bodies'])]);assert overlap<=.003
            input_evidence.update(anchor_native_hand_depth_m=float(depth[hand].max()),anchor_geometric_hand_depth_m=overlap)
        take=(rt>=c['contact_interval'][0]/30)&(rt<c.get('contact_release_evidence',{}).get('finger_opening_interval_frames',[len(t)])[0]/30)
        forces=np.median(np.linalg.norm(z['object_robot_force'][take],axis=-1),axis=0)
        if inverse_actuation:assert 'native_contact_min_separation' in z
        if 'native_contact_min_separation' in z:
            hand=np.array([any(n.startswith(s+'_hand_') or n in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in c['active_hands']) for n in raw['robot_contact_filter_bodies']])
            depth=-z['native_contact_min_separation'];bad=(depth[:,hand]>.003).any(1)|(depth[:,~hand]>.001).any(1)
            if bad.any():unsafe_time=float(rt[np.flatnonzero(bad)[0]])
        if inverse_actuation:
            # Resampling already clipped 200-Hz drives into a 30-Hz reference
            # changes the next replay's interpolation/clamping order, including
            # its supposedly unchanged prefix. Reuse the original zero-control
            # reference commands exactly; unsupported control recipes fail.
            from .refinement_evidence import original_zero_control_motor_history
            source_targets=original_zero_control_motor_history(data['finger_joint_positions'],case['profile'])
            source_torque=np.stack([np.interp(t,rt,z['finger_torque'][:,j]) for j in range(14)],-1)
            Q[:,36:]=physical[:,36:]
    if prefix_only:
        anchor=int(round(a.acquisition_anchor*30));future=t>a.acquisition_anchor
        assert abs(t[anchor]-a.acquisition_anchor)<1e-7
        assert np.linalg.norm(actual[:anchor+1,:3]-O[:anchor+1,:3],axis=1).max()<.05
        root_delta=Rotation.from_quat(physical[anchor,[4,5,6,3]])*Rotation.from_quat(Q[anchor,[4,5,6,3]]).inv()
        object_delta=Rotation.from_quat(actual[anchor,[4,5,6,3]])*Rotation.from_quat(O[anchor,[4,5,6,3]]).inv()
        physical[future,:3]=Q[future,:3]+physical[anchor,:3]-Q[anchor,:3]
        physical[future,7:]=Q[future,7:]+physical[anchor,7:]-Q[anchor,7:]
        physical[future,3:7]=(root_delta*Rotation.from_quat(Q[future][:,[4,5,6,3]])).as_quat()[:,[3,0,1,2]]
        actual[future,:3]=O[future,:3]+actual[anchor,:3]-O[anchor,:3]
        actual[future,3:]=(object_delta*Rotation.from_quat(O[future][:,[4,5,6,3]])).as_quat()[:,[3,0,1,2]]
    load_bodies=[max((float(forces[j]),n) for j,n in enumerate(raw['robot_contact_filter_bodies']) if n.startswith(s+'_hand_'))[1] for s in c['active_hands']]
    a.output.mkdir(parents=True,exist_ok=False);planning=a.output/'planning_references';planning.mkdir()
    scenario=a.output/'tracking_scenario.npz';rotation=lambda x:Rotation.from_quat(x[:,[4,5,6,3]])
    np.savez(scenario,time=t,finger_error=physical[:,36:]-Q[:,36:],finger_names=np.array(names[29:]),body_joint_error=physical[:,7:36]-Q[:,7:36],body_joint_names=np.array(names[:29]),root_position_error_world=physical[:,:3]-Q[:,:3],root_rotation_error_wxyz=(rotation(physical)*rotation(Q).inv()).as_quat()[:,[3,0,1,2]],object_position_error_world=actual[:,:3]-O[:,:3],object_rotation_error_wxyz=(rotation(actual)*rotation(O).inv()).as_quat()[:,[3,0,1,2]])
    pd={k:v.copy() for k,v in data.items()};pd['finger_joint_positions']=Q[:,36:].copy();pd['finger_physical_joint_positions']=Q[:,36:].copy();pf=planning/c['reference'];np.savez(pf,**pd)
    spec=dict(path=str(scenario.resolve()),sha256=digest(scenario),source_reference_sha256=digest(pf),source_data=str(trace.resolve()),source_data_sha256=digest(trace),source_report_sha256=digest(a.probe/'report.json'),object_guard_until_s=0.,object_guard_after_s=0.)
    meta=copy.deepcopy(c);meta.update(reference_sha256=digest(pf),native_tracking_clearance=spec,measured_task_contacts=dict(load_bodies=load_bodies));meta.pop('finger_motor_reference',None);meta.pop('grasp_posture_lock',None);meta.pop('grasp_motion_targets',None)
    editable_fingers=getattr(problem_type,'editable_fingers',False)
    if editable_fingers or not inverse_actuation:
        acquired=np.flatnonzero((actual[:,2]-np.median(actual[:15,2])>.08)&(np.linalg.norm(actual[:,:3]-O[:,:3],axis=1)<.05))
        assert len(acquired)
        meta['measured_acquired_frame']=int(np.ceil((t[acquired[0]]+.1)*30))
        meta['measured_pad_hold_first_frame']=meta['measured_acquired_frame']
        from .refinement_evidence import contact_repair_first_frame,known_upper_body_fault_time
        unsafe_time=known_upper_body_fault_time(unsafe_time,checked,fingers_only=getattr(problem_type,'freeze_body',False))
        meta['measured_acquired_frame']=contact_repair_first_frame(meta['measured_acquired_frame'],unsafe_time)
    if prefix_only:
        assert meta['measured_acquired_frame']<anchor
        meta['measured_task_edit_last_frame']=anchor-1;meta['measured_pad_hold_first_frame']=anchor
        spec['scope']='Observed native errors through the safe acquisition anchor only; held anchor errors beyond that point are a reporting scenario, not measured later behavior. The later motion is immutable.'
    pm=copy.deepcopy(manifest);pm['clips']=[meta];(planning/'manifest.json').write_text(json.dumps(pm,indent=2))
    model=RegisteredModel(planning,meta);problem=problem_type(model,Q,Q.copy(),O,names,wrists(model,Q,O,names));problem.output_dir=a.output
    # Exact timestamp check of the error scenario before any optimization.
    for i in range(len(t)):
        model.pose(Q[i],O[i],names,collisions=False);prev=problem.tracking_clearance.apply(i)
        world_rotation=Rotation.from_matrix(model.R)*Rotation.from_quat(model.d.qpos[[4,5,6,3]])
        assert (world_rotation*Rotation.from_quat(physical[i,[4,5,6,3]]).inv()).magnitude()<2e-7
        predicted=np.r_[model.R@model.d.qpos[:3]+model.t,physical[i,3:7],[model.d.qpos[model.m.jnt_qposadr[model.m.joint(n).id]] for n in names]]
        np.testing.assert_allclose(predicted,physical[i],atol=2e-7);problem.tracking_clearance.restore(prev)
    history=[];result=problem.global_refine(Q.copy(),history)
    if not editable_fingers:result[:,36:]=Q[:,36:]
    if getattr(problem_type,'freeze_body',False):result[:,7:36]=Q[:,7:36]
    np.testing.assert_array_equal(result[:problem.edit_first_frame],Q[:problem.edit_first_frame])
    if prefix_only:np.testing.assert_array_equal(result[anchor:],Q[anchor:])
    np.testing.assert_array_equal(result[:,:7],Q[:,:7]);np.testing.assert_array_equal(result[:,7:19],Q[:,7:19])
    refsout=a.output/'references';states=a.output/'states';refsout.mkdir();states.mkdir();new=copy.deepcopy(manifest)
    evidence=dict(method=problem_type.__doc__ or __doc__,source_case_sha256=digest(trace),source_task_audit_sha256=digest(a.audit),load_bodies=load_bodies,tracking_scenario=spec,root_legs_scene_object_unchanged=True,all_motor_references_unchanged=not editable_fingers,acquisition_prefix_fixed_until_frame=problem.edit_first_frame,maximum_body_joint_change_rad=float(abs(result[:,7:36]-Q[:,7:36]).max()),fresh_native_required=True)
    evidence['input_carry_evidence']=input_evidence
    evidence['first_known_controlled_contact_fault_s']=unsafe_time
    if hasattr(problem,'fixed_wrist_frame_scope'):evidence['fixed_wrist_frame_scope']=problem.fixed_wrist_frame_scope
    if prefix_only:evidence.update(last_editable_frame=problem.edit_last_frame,candidate_suffix_bitwise_preserved_from_frame=anchor)
    evidence['measured_contact_prediction_targets']=dict(loaded_hand_object_maximum_deflection_m=.0015,nominal_clearance_m=.00025,final_native_hand_limit_m=.003,independent_qualification_limits_unchanged=True,scope='Allow bounded force-bearing contact in the measured error scenario only. Nominal geometry constraints retain positive clearance; no measured scenario certifies fresh dynamics.')
    for v in new['clips']:
        dst=refsout/v['reference']
        if v['clip']!=a.clip:dst.symlink_to((refs/v['reference']).resolve());continue
        data['body_joint_positions']=result[:,7:36]
        if inverse_actuation:
            gains=raw['finger_gains'];kp=np.array(gains['joint_stiffness']);kd=np.array(gains['joint_damping']);effort=np.array(gains['joint_effort_limits'])
            for value in [kp,kd,effort]:np.testing.assert_allclose(value,np.tile(value[0],(len(value),1)))
            kp,kd,effort=kp[0],kd[0],effort[0];assert (kp>0).all() and abs(source_torque).max()<=effort.max()+1e-5
            ff=np.gradient(result[:,36:],t,axis=0)*(kd/kp)
            inverse=result[:,36:]+source_torque/kp+ff
            blend=np.clip((t-t[problem.edit_first_frame])/.1,0.,1.);blend=blend**3*(10+blend*(-15+6*blend))
            data['finger_joint_positions']=(1-blend[:,None])*source_targets+blend[:,None]*inverse
            np.testing.assert_array_equal(data['finger_joint_positions'][:problem.edit_first_frame],source_targets[:problem.edit_first_frame])
            data['finger_physical_joint_positions']=result[:,36:];data['finger_velocity_feedforward_rad']=ff
            data['finger_torque_feedforward_Nm']=source_torque;data['finger_inverse_drive_blend']=blend
            old_motor=copy.deepcopy(v.get('finger_motor_reference'));v['previous_finger_motor_reference_before_inverse_drive']=old_motor
            v['finger_motor_reference']=dict(method='Physical finger trajectory plus source implicit-drive torque/stiffness and desired velocity*damping/stiffness. Original zero-control reference commands retained bitwise through the clean prefix, then a 0.1s blend. Torque estimates are not an exact inverse-dynamics certificate; zero-residual native replay required.',physical_audit_channel='finger_physical_joint_positions',controller_channel='finger_joint_positions',source_native_data_sha256=digest(trace),velocity_feedforward=dict(kd_over_kp_seconds=(kd/kp).tolist()),inverse_drive=True,original_motor_prefix_bitwise_preserved=True)
            if 'materialized_contact_preload' in v:v['superseded_materialized_contact_preload']=v.pop('materialized_contact_preload')
            evidence.update(physical_initializer='Recorded native physical fingers; no inherited nominal finger-error offset',first_source_native_violation_s=unsafe_time,source_torque_estimate_used=True,maximum_torque_position_offset_rad=float(abs(source_torque/kp).max()),maximum_physical_finger_change_rad=float(abs(result[:,36:]-Q[:,36:]).max()),fresh_zero_residual_required=True)
        elif editable_fingers:
            delta=result[:,36:]-Q[:,36:]
            kp=np.array(raw['finger_gains']['joint_stiffness']);kd=np.array(raw['finger_gains']['joint_damping'])
            for value in [kp,kd]:np.testing.assert_allclose(value,np.tile(value[0],(len(value),1)))
            assert (kp>0).all();gain=kd[0]/kp[0]
            old_gain=c.get('finger_motor_reference',{}).get('velocity_feedforward',{}).get('kd_over_kp_seconds')
            if old_gain is not None:np.testing.assert_allclose(gain,old_gain)
            extra_ff=np.gradient(delta,t,axis=0)*gain;extra_ff[:problem.edit_first_frame]=0.
            if prefix_only:extra_ff[anchor:]=0.
            original_motor=data['finger_joint_positions'].copy()
            data['finger_physical_joint_positions']=result[:,36:];data['finger_joint_positions']+=delta+extra_ff
            data['finger_velocity_feedforward_rad']=data.get('finger_velocity_feedforward_rad',np.zeros_like(extra_ff))+extra_ff
            if prefix_only:
                np.testing.assert_array_equal(data['finger_joint_positions'][anchor:],original_motor[anchor:])
            evidence.update(maximum_physical_finger_change_rad=float(abs(delta).max()),maximum_motor_reference_change_rad=float(abs(delta+extra_ff).max()),physical_delta_and_existing_damping_feedforward_baked=True)
        np.savez(dst,**data);v.update(reference_sha256=digest(dst),measured_task_contact_refinement=evidence)
    metrics={};cases=[]
    for label,V in [('parent',Q),('candidate',result)]:
        f=states/(a.clip+'_'+label+'.npz');np.savez(f,time=t,qpos=V,object_pose_wxyz=O,joint_names=np.array(names));metrics[label]=audit(model,t,V,O,names,True);cases.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=f.name,data_sha256=digest(f),kinematic_calibration=c['kinematic_calibration'],termination=['Measured contact-window hypothesis; native certification pending']))
    (refsout/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(refsout.resolve())
    for row in cases:
        paired=refs if row['label']=='parent' else refsout
        row.update(reference_dir=str(paired.resolve()),reference_manifest_sha256=digest(paired/'manifest.json'))
    if inverse_actuation:b['pickup_probe']=dict(profiles=[dict(label='inverse_drive_zero_repeat'+str(i),parameters=[0.]*8,ramp=False,playback_rate=1.) for i in range(32)])
    (a.output/'bundle.json').write_text(json.dumps(b,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence,history=history,clips=[dict(clip=a.clip,metrics=metrics)]),indent=2))


if __name__=='__main__':main()
