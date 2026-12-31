"""Clear measured release contacts with bounded pose-preserving arm windows.

Use a complete native carry as a geometry-error scenario, never as a replacement
object reference. Keep acquisition, carry, all finger commands and physical
finger targets, root, legs, scene and object fixed. Reuse the approved overlapping
window solver with small arm/waist bounds. A prediction never approves a motion:
fresh native and synchronized visual evidence remain mandatory.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from .reference_diagnostics import RegisteredModel,digest
from .polish_loaded_grasp import LocalLoadedGraspProblem
from .repair_reference_support import wrists
from .stance_lock import audit


class FixedMotorReleaseProblem(LocalLoadedGraspProblem):
    def __init__(self,*args):
        super().__init__(*args)
        values=self.seed[:,self.indices]
        width=np.array([.04 if self.names[j-7].startswith('waist_') else .18 for j in self.indices])
        self.low=np.maximum(self.low,values-width);self.high=np.minimum(self.high,values+width)
        # A contact-deflected physical state is not a soft position target.
        self.low[:,self.fingers]=values[:,self.fingers]-2e-9
        self.high[:,self.fingers]=values[:,self.fingers]+2e-9
        self.wrist_weight=100.;self.orientation_weight=10.
        self.edit_first_frame=self.model.clip['contact_release_evidence']['finger_opening_interval_frames'][0]+1
        self.edit_last_frame=len(self.seed)-1

    def pair_controllable(self,a,b,i=None,u=0.):
        bodies=[self.m.body(self.m.geom_bodyid[g]).name for g in [a,b]]
        for side in self.model.clip['active_hands']:
            def hand(n):return n.startswith(side+'_hand_') or n in [side+'_wrist_yaw_link',side+'_rubber_hand']
            if all(hand(n) for n in bodies):return False
        return super().pair_controllable(a,b,i,u)


def main(problem_type=FixedMotorReleaseProblem):
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['candidate','probe','audit','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True);a=p.parse_args()
    raw=json.loads((a.probe/'report.json').read_text());checked=json.loads(a.audit.read_text());assert raw['complete'] and checked['complete']
    editable_fingers=getattr(problem_type,'editable_fingers',False)
    assert checked['task_motion_screen_passed'] or editable_fingers,'A failed release requires the explicitly scoped disengagement synthesizer'
    case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data];trace=a.probe/case['data'];assert digest(trace)==case['data_sha256']==checked['raw_data_sha256'] and digest(a.probe/'report.json')==checked['raw_report_sha256']
    b=json.loads((a.candidate/'bundle.json').read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());c=next(c for c in manifest['clips'] if c['clip']==a.clip)
    assert c['reference_sha256']==case['reference_sha256'] or c['materialized_contact_preload']['source_reference_sha256']==case['reference_sha256']
    model=RegisteredModel(refs,c);t,_,O,names=model.load()
    with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
    Q=np.c_[data['root_pose_wxyz'],data['body_joint_positions'],data['finger_physical_joint_positions']]
    with np.load(trace) as z:
        rt=z['time'];actual=np.c_[np.stack([np.interp(t,rt,z['object_pose_wxyz'][:,j]) for j in range(3)],-1),Slerp(rt,Rotation.from_quat(z['object_pose_wxyz'][:,[4,5,6,3]]))(t).as_quat()[:,[3,0,1,2]]]
        physical=np.stack([np.interp(t,rt,z['qpos'][:,36+j]) for j in range(14)],-1)
        body_actual=np.stack([np.interp(t,rt,z['qpos'][:,j]) for j in range(36)],-1)
        body_actual[:,3:7]=Slerp(rt,Rotation.from_quat(z['qpos'][:,[4,5,6,3]]))(t).as_quat()[:,[3,0,1,2]]
    observed_scenario_error=float(np.linalg.norm(actual[:,:3]-O[:,:3],axis=1).max())
    handoff_evidence=None
    first_edit=c['contact_release_evidence']['finger_opening_interval_frames'][0]+1
    if editable_fingers:
        assert checked['metrics']['expected_supported_finish']
        with np.load(a.audit.parent/'support_contact_masks.npz') as z:
            masks={k:z[k].copy() for k in z.files};supported=z['actual_support'];stamps=z['time'];errors=z['object_error_m']
        with np.load(trace) as z:
            pose=z['object_pose_wxyz'];reference=z['reference_object']
        near=np.linalg.norm(pose[:,:2]-reference[-1,:2],axis=1)<.05
        elevated=pose[:,2]-pose[0,2]>.5*(reference[:,2].max()-reference[0,2])
        width=max(1,int(round(.1/np.median(np.diff(stamps)))))
        stable=np.convolve((supported&near&elevated&(errors<.05)).astype(int),np.ones(width,dtype=int),mode='valid')==width
        assert stable.any(),'No stable measured load transfer near the target support'
        first_edit=max(c['contact_interval'][0]+1,int(np.ceil(stamps[np.flatnonzero(stable)[0]+width-1]*30)))
        if not checked['task_motion_screen_passed']:
            from .refinement_evidence import supported_handoff_input
            handoff_evidence=supported_handoff_input(checked,stamps,pose,reference,masks)
            handoff=handoff_evidence['safe_handoff_time_s'];sample=np.minimum(t,handoff)
            # Retain observed correlated errors only through the real handoff.
            # The later dropped/dragged object never becomes a target/scenario.
            error=actual[:,:3]-O[:,:3]
            object_delta=Rotation.from_quat(actual[:,[4,5,6,3]])*Rotation.from_quat(O[:,[4,5,6,3]]).inv()
            held_error=np.column_stack([np.interp(sample,t,error[:,j]) for j in range(3)])
            held_rotation=Slerp(t,object_delta)(sample)
            actual=np.c_[O[:,:3]+held_error,(held_rotation*Rotation.from_quat(O[:,[4,5,6,3]])).as_quat()[:,[3,0,1,2]]]
            end=c['contact_release_evidence']['finger_opening_interval_frames'][1]/30
            u=np.clip((t-handoff)/max(end-handoff,.1),0.,1.);fade=1-u**3*(10+u*(-15+6*u))
            def bounded_error(measured,base):
                error=measured-base;return base+np.column_stack([np.interp(sample,t,error[:,j]) for j in range(error.shape[1])])*fade[:,None]
            physical=bounded_error(physical,Q[:,36:])
            body_actual[:,:3]=bounded_error(body_actual[:,:3],Q[:,:3]);body_actual[:,7:36]=bounded_error(body_actual[:,7:36],Q[:,7:36])
            delta=Rotation.from_quat(body_actual[:,[4,5,6,3]])*Rotation.from_quat(Q[:,[4,5,6,3]]).inv()
            delta=Slerp(t,delta)(sample)
            body_actual[:,3:7]=(Rotation.from_rotvec(delta.as_rotvec()*fade[:,None])*Rotation.from_quat(Q[:,[4,5,6,3]])).as_quat()[:,[3,0,1,2]]
        print('MEASURED_LOAD_TRANSFER',a.clip,first_edit,first_edit/30,flush=True)
    scenario_error=float(np.linalg.norm(actual[:,:3]-O[:,:3],axis=1).max());asset=next(v for v in b['clips'] if v['clip']==a.clip)
    assert checked['metrics']['carry_max_object_error_m']<.05
    assert scenario_error<.5*max(asset['extent']),'Reject dropped or remote object scenarios'
    a.output.mkdir(parents=True,exist_ok=False);planning=a.output/'planning_references';planning.mkdir()
    scenario=a.output/'tracking_scenario.npz';delta=Rotation.from_quat(actual[:,[4,5,6,3]])*Rotation.from_quat(O[:,[4,5,6,3]]).inv()
    root_delta=Rotation.from_quat(body_actual[:,[4,5,6,3]])*Rotation.from_quat(Q[:,[4,5,6,3]]).inv()
    np.savez(scenario,time=t,finger_error=physical-Q[:,36:],finger_names=np.array(names[29:]),body_joint_error=body_actual[:,7:36]-Q[:,7:36],body_joint_names=np.array(names[:29]),root_position_error_world=body_actual[:,:3]-Q[:,:3],root_rotation_error_wxyz=root_delta.as_quat()[:,[3,0,1,2]],object_position_error_world=actual[:,:3]-O[:,:3],object_rotation_error_wxyz=delta.as_quat()[:,[3,0,1,2]])
    planning_data={k:v.copy() for k,v in data.items()};planning_data['finger_joint_positions']=data['finger_physical_joint_positions'].copy();pf=planning/c['reference'];np.savez(pf,**planning_data)
    spec=dict(path=str(scenario.resolve()),sha256=digest(scenario),source_reference_sha256=digest(pf),source_data=str(trace.resolve()),source_data_sha256=digest(trace),source_report_sha256=digest(a.probe/'report.json'),object_guard_until_s=0.,object_guard_after_s=c['contact_release_evidence']['finger_opening_interval_frames'][0]/30,method='Measured physical fingers minus the physical planning channel, with correlated measured object pose. Motor commands are separate and unchanged; source task audit passed, but mechanics still require repair.')
    if handoff_evidence:spec.update(method='Observed correlated errors through a real supported handoff; hold only its bounded object error and fade held body/finger error during disengagement. Failed future excluded. This is a hypothetical planning scenario, not an actual completed release.',supported_handoff_input=handoff_evidence)
    meta=copy.deepcopy(c);meta.update(reference_sha256=digest(pf),native_tracking_clearance=spec,motion_revision_interval_frames=[first_edit,len(Q)-1],measured_supported_disengagement_frame=first_edit);meta.pop('finger_motor_reference',None)
    pm=copy.deepcopy(manifest);pm.update(clips=[meta],status='Physical planning view only; not a training/reference command export');(planning/'manifest.json').write_text(json.dumps(pm,indent=2))
    model=RegisteredModel(planning,meta);problem=problem_type(model,Q,Q.copy(),O,names,wrists(model,Q,O,names));problem.output_dir=a.output
    history=[];result=problem.global_refine(Q.copy(),history)
    if not editable_fingers:result[:,36:]=Q[:,36:]
    opening=c['contact_release_evidence']['finger_opening_interval_frames'][0]
    np.testing.assert_array_equal(result[:first_edit],Q[:first_edit]);np.testing.assert_array_equal(result[:,:7],Q[:,:7]);np.testing.assert_array_equal(result[:,7:19],Q[:,7:19])
    if not editable_fingers:np.testing.assert_array_equal(result[:,36:],Q[:,36:])
    outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir();new=copy.deepcopy(manifest)
    evidence=dict(method=problem_type.__doc__ or __doc__,source_candidate_report_sha256=digest(a.candidate/'report.json'),source_raw_report_sha256=digest(a.probe/'report.json'),source_case_sha256=digest(trace),task_audit_sha256=digest(a.audit),tracking_scenario=spec,maximum_measured_release_scenario_displacement_m=scenario_error,independent_object_reference_unchanged=True,first_edit_frame=first_edit,acquisition_prefix_root_and_legs_bitwise_fixed=True,all_finger_commands_fixed=not editable_fingers,arm_deviation_bound_rad=.18,waist_deviation_bound_rad=.04,maximum_joint_change_rad=float(abs(result[:,7:36]-Q[:,7:36]).max()),fresh_native_required=True)
    evidence.update(supported_handoff_input=handoff_evidence,observed_source_maximum_object_error_m=observed_scenario_error,source_failed_future_excluded=bool(handoff_evidence))
    if hasattr(problem,'withdrawal_proposal'):evidence['contact_normal_withdrawal_proposal']=problem.withdrawal_proposal
    for v in new['clips']:
        dest=outrefs/v['reference']
        if v['clip']!=a.clip:dest.symlink_to((refs/v['reference']).resolve());continue
        data['body_joint_positions']=result[:,7:36]
        if editable_fingers:
            physical_delta=result[:,36:]-Q[:,36:]
            stiffness=np.asarray(raw['finger_gains']['joint_stiffness']);damping=np.asarray(raw['finger_gains']['joint_damping'])
            for value in [stiffness,damping]:np.testing.assert_allclose(value,np.tile(value[0],(len(value),1)))
            assert (stiffness>0).all();gain=damping[0]/stiffness[0]
            prior_gain=c.get('finger_motor_reference',{}).get('velocity_feedforward',{}).get('kd_over_kp_seconds')
            if prior_gain is not None:np.testing.assert_allclose(gain,prior_gain)
            extra_ff=np.gradient(physical_delta,t,axis=0)*gain;extra_ff[:first_edit]=0.
            correction=physical_delta+extra_ff
            data['finger_physical_joint_positions']=result[:,36:];data['finger_joint_positions']+=correction
            data['finger_velocity_feedforward_rad']+=extra_ff
            evidence.update(maximum_physical_finger_change_rad=float(abs(physical_delta).max()),maximum_motor_command_change_rad=float(abs(correction).max()),physical_delta_and_existing_damping_feedforward_baked=True)
        np.savez(dest,**data);v.update(reference_sha256=digest(dest),measured_release_refinement=evidence)
    metrics={};cases=[]
    for label,V in [('parent',Q),('candidate',result)]:
        f=states/(a.clip+'_'+label+'.npz');np.savez(f,time=t,qpos=V,object_pose_wxyz=O,joint_names=np.array(names));metrics[label]=audit(model,t,V,O,names,True);cases.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=f.name,data_sha256=digest(f),kinematic_calibration=c['kinematic_calibration'],termination=['Measured release refinement; unapproved kinematic reference']))
    predicted=result.copy();predicted[:,:3]+=body_actual[:,:3]-Q[:,:3]
    predicted[:,3:7]=(root_delta*Rotation.from_quat(result[:,[4,5,6,3]])).as_quat()[:,[3,0,1,2]]
    predicted[:,7:36]+=body_actual[:,7:36]-Q[:,7:36];predicted[:,36:]+=physical-Q[:,36:]
    metrics['bounded_handoff_scenario_prediction' if handoff_evidence else 'measured_error_prediction']=audit(model,t,predicted,actual,names,True)
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,measured_release_refinement=evidence,history=history,clips=[dict(clip=a.clip,metrics=metrics)]),indent=2));print('MEASURED_RELEASE_WINDOW',a.clip,evidence,flush=True)


if __name__=='__main__':main()
