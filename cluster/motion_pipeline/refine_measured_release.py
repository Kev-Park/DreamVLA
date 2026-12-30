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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['candidate','probe','audit','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True);a=p.parse_args()
    raw=json.loads((a.probe/'report.json').read_text());checked=json.loads(a.audit.read_text());assert raw['complete'] and checked['task_motion_screen_passed']
    case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data];trace=a.probe/case['data'];assert digest(trace)==case['data_sha256']==checked['raw_data_sha256'] and digest(a.probe/'report.json')==checked['raw_report_sha256']
    b=json.loads((a.candidate/'bundle.json').read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());c=next(c for c in manifest['clips'] if c['clip']==a.clip)
    assert c['materialized_contact_preload']['source_reference_sha256']==case['reference_sha256']
    model=RegisteredModel(refs,c);t,_,O,names=model.load()
    with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
    Q=np.c_[data['root_pose_wxyz'],data['body_joint_positions'],data['finger_physical_joint_positions']]
    with np.load(trace) as z:
        rt=z['time'];actual=np.c_[np.stack([np.interp(t,rt,z['object_pose_wxyz'][:,j]) for j in range(3)],-1),Slerp(rt,Rotation.from_quat(z['object_pose_wxyz'][:,[4,5,6,3]]))(t).as_quat()[:,[3,0,1,2]]]
        physical=np.stack([np.interp(t,rt,z['qpos'][:,36+j]) for j in range(14)],-1)
    scenario_error=float(np.linalg.norm(actual[:,:3]-O[:,:3],axis=1).max());asset=next(v for v in b['clips'] if v['clip']==a.clip)
    assert checked['metrics']['carry_max_object_error_m']<.05
    assert scenario_error<.5*max(asset['extent']),'Reject dropped or remote object scenarios'
    a.output.mkdir(parents=True,exist_ok=False);planning=a.output/'planning_references';planning.mkdir()
    scenario=a.output/'tracking_scenario.npz';delta=Rotation.from_quat(actual[:,[4,5,6,3]])*Rotation.from_quat(O[:,[4,5,6,3]]).inv()
    np.savez(scenario,time=t,finger_error=physical-Q[:,36:],finger_names=np.array(names[29:]),object_position_error_world=actual[:,:3]-O[:,:3],object_rotation_error_wxyz=delta.as_quat()[:,[3,0,1,2]])
    planning_data={k:v.copy() for k,v in data.items()};planning_data['finger_joint_positions']=data['finger_physical_joint_positions'].copy();pf=planning/c['reference'];np.savez(pf,**planning_data)
    spec=dict(path=str(scenario.resolve()),sha256=digest(scenario),source_reference_sha256=digest(pf),source_data=str(trace.resolve()),source_data_sha256=digest(trace),source_report_sha256=digest(a.probe/'report.json'),object_guard_until_s=0.,object_guard_after_s=c['contact_release_evidence']['finger_opening_interval_frames'][0]/30,method='Measured physical fingers minus the physical planning channel, with correlated measured object pose. Motor commands are separate and unchanged; source task audit passed, but mechanics still require repair.')
    meta=copy.deepcopy(c);meta.update(reference_sha256=digest(pf),native_tracking_clearance=spec,motion_revision_interval_frames=[c['contact_release_evidence']['finger_opening_interval_frames'][0]+1,len(Q)-1]);meta.pop('finger_motor_reference',None)
    pm=copy.deepcopy(manifest);pm.update(clips=[meta],status='Physical planning view only; not a training/reference command export');(planning/'manifest.json').write_text(json.dumps(pm,indent=2))
    model=RegisteredModel(planning,meta);problem=FixedMotorReleaseProblem(model,Q,Q.copy(),O,names,wrists(model,Q,O,names));problem.output_dir=a.output
    history=[];result=problem.global_refine(Q.copy(),history);result[:,36:]=Q[:,36:]
    opening=c['contact_release_evidence']['finger_opening_interval_frames'][0]
    np.testing.assert_array_equal(result[:opening+1],Q[:opening+1]);np.testing.assert_array_equal(result[:,:7],Q[:,:7]);np.testing.assert_array_equal(result[:,7:19],Q[:,7:19]);np.testing.assert_array_equal(result[:,36:],Q[:,36:])
    outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir();new=copy.deepcopy(manifest)
    evidence=dict(method=__doc__,source_candidate_report_sha256=digest(a.candidate/'report.json'),source_raw_report_sha256=digest(a.probe/'report.json'),source_case_sha256=digest(trace),task_audit_sha256=digest(a.audit),tracking_scenario=spec,maximum_measured_release_scenario_displacement_m=scenario_error,independent_object_reference_unchanged=True,first_edit_frame=opening+1,acquisition_carry_root_legs_and_fingers_bitwise_fixed=True,arm_deviation_bound_rad=.18,waist_deviation_bound_rad=.04,maximum_joint_change_rad=float(abs(result[:,7:36]-Q[:,7:36]).max()),fresh_native_required=True)
    for v in new['clips']:
        dest=outrefs/v['reference']
        if v['clip']!=a.clip:dest.symlink_to((refs/v['reference']).resolve());continue
        data['body_joint_positions']=result[:,7:36];np.savez(dest,**data);v.update(reference_sha256=digest(dest),measured_release_refinement=evidence)
    metrics={};cases=[]
    for label,V in [('parent',Q),('candidate',result)]:
        f=states/(a.clip+'_'+label+'.npz');np.savez(f,time=t,qpos=V,object_pose_wxyz=O,joint_names=np.array(names));metrics[label]=audit(model,t,V,O,names,True);cases.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=f.name,data_sha256=digest(f),kinematic_calibration=c['kinematic_calibration'],termination=['Measured release refinement; unapproved kinematic reference']))
    predicted=result.copy();predicted[:,36:]=physical;metrics['measured_error_prediction']=audit(model,t,predicted,actual,names,True)
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,measured_release_refinement=evidence,history=history,clips=[dict(clip=a.clip,metrics=metrics)]),indent=2));print('MEASURED_RELEASE_WINDOW',a.clip,evidence,flush=True)


if __name__=='__main__':main()
