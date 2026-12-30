"""Clear a measured supported-release hand intersection with local arm IK.

Use a complete nearby native carry as a geometry-error scenario, never as a
replacement object reference. Keep acquisition, carry, physical fingers, motor
commands, body placement, scene and independent object fixed. Project only the
released wrist's observed route and fit its own seven arm joints. Every output
remains unapproved until fresh native and synchronized visual checks pass.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation,Slerp
from .reference_diagnostics import RegisteredModel,digest
from .grasp_approach import project_release
from .stance_lock import audit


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
    Q=np.c_[data['root_pose_wxyz'],data['body_joint_positions'],data['finger_physical_joint_positions']];parent=Q.copy()
    with np.load(trace) as z:
        rt=z['time'];actual=np.c_[np.stack([np.interp(t,rt,z['object_pose_wxyz'][:,j]) for j in range(3)],-1),Slerp(rt,Rotation.from_quat(z['object_pose_wxyz'][:,[4,5,6,3]]))(t).as_quat()[:,[3,0,1,2]]]
        physical=np.stack([np.interp(t,rt,z['qpos'][:,36+j]) for j in range(14)],-1)
    scenario_error=float(np.linalg.norm(actual[:,:3]-O[:,:3],axis=1).max())
    # The accepted task audit constrains the loaded carry and stable endpoint.
    # Its supported release may still contain a knock/oscillation that this
    # local repair is intended to remove. Keep that measured obstacle scenario
    # distinct from the unchanged reference; reject object-sized excursions.
    asset=next(v for v in b['clips'] if v['clip']==a.clip)
    assert checked['metrics']['carry_max_object_error_m']<.05
    assert scenario_error<.5*max(asset['extent']),'Do not use a dropped or remote prop as a release-clearance scenario'
    opening,departure=c['contact_release_evidence']['finger_opening_interval_frames'];goals={};checks={}
    for side in c['active_hands']:
        body=model.m.body(side+'_wrist_yaw_link').id;position=[];rotation=[]
        for i in range(len(Q)):
            model.pose(Q[i],O[i],names,collisions=False);position.append(model.R@model.d.xpos[body]+model.t);rotation.append(model.R@model.d.xmat[body].reshape(3,3))
        position=np.array(position);rotation=np.array(rotation)
        proposed,checks[side]=project_release(model,Q[opening],O[opening],names,side,position,rotation,physical,actual,opening,departure)
        goals[side]=(proposed,rotation)
    maximum_position=maximum_angle=0.
    for side,(position,rotation) in goals.items():
        cols=7+np.array([j for j,n in enumerate(names[:29]) if n.startswith(side+'_') and any(k in n for k in ['shoulder','elbow','wrist'])]);joints=np.array([model.m.joint(names[j-7]).id for j in cols]);dofs=model.m.jnt_dofadr[joints];bounds=model.m.jnt_range[joints];body=model.m.body(side+'_wrist_yaw_link').id
        for i in range(opening+1,len(Q)):
            prior=parent[i,cols];lo=np.maximum(bounds[:,0],Q[i-1,cols]-7.2/30);hi=np.minimum(bounds[:,1],Q[i-1,cols]+7.2/30);assert (lo<hi).all()
            pgoal=model.R.T@(position[i]-model.t);Bgoal=model.R.T@rotation[i]
            def value(v,jac=False):
                probe=Q[i].copy();probe[cols]=v;model.pose(probe,O[i],names,collisions=False)
                if jac:
                    P,A=np.zeros((2,3,model.m.nv));mj.mj_jacBody(model.m,model.d,P,A,body);return np.vstack([1000*P[:,dofs],-100*A[:,dofs],.01*np.eye(len(v))])
                return np.r_[1000*(model.d.xpos[body]-pgoal),100*Rotation.from_matrix(Bgoal@model.d.xmat[body].reshape(3,3).T).as_rotvec(),.01*(v-prior)]
            fit=least_squares(value,np.clip(prior,lo+1e-9,hi-1e-9),jac=lambda v:value(v,True),bounds=(lo,hi),max_nfev=80,ftol=1e-10,xtol=1e-10,gtol=1e-10);Q[i,cols]=fit.x;value(fit.x)
            maximum_position=max(maximum_position,float(np.linalg.norm(model.d.xpos[body]-pgoal)));maximum_angle=max(maximum_angle,float(Rotation.from_matrix(Bgoal@model.d.xmat[body].reshape(3,3).T).magnitude()))
    np.testing.assert_array_equal(Q[:opening+1],parent[:opening+1]);np.testing.assert_array_equal(Q[:,:7],parent[:,:7]);np.testing.assert_array_equal(Q[:,36:],parent[:,36:])
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir();new=copy.deepcopy(manifest)
    evidence=dict(method=__doc__,source_candidate_report_sha256=digest(a.candidate/'report.json'),source_raw_report_sha256=digest(a.probe/'report.json'),source_case_sha256=digest(trace),task_audit_sha256=digest(a.audit),maximum_measured_release_scenario_displacement_m=scenario_error,independent_object_reference_unchanged=True,release_projection=checks,first_edit_frame=opening+1,acquisition_carry_and_fingers_bitwise_fixed=True,maximum_arm_ik_position_error_m=maximum_position,maximum_arm_ik_angle_error_rad=maximum_angle,maximum_joint_change_rad=float(abs(Q-parent).max()),fresh_native_required=True)
    for v in new['clips']:
        dest=outrefs/v['reference']
        if v['clip']!=a.clip:dest.symlink_to((refs/v['reference']).resolve());continue
        data['body_joint_positions']=Q[:,7:36];np.savez(dest,**data);v.update(reference_sha256=digest(dest),measured_release_refinement=evidence)
    metrics={};cases=[]
    for label,V in [('parent',parent),('candidate',Q)]:
        f=states/(a.clip+'_'+label+'.npz');np.savez(f,time=t,qpos=V,object_pose_wxyz=O,joint_names=np.array(names));metrics[label]=audit(model,t,V,O,names,True);cases.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=f.name,data_sha256=digest(f),kinematic_calibration=c['kinematic_calibration'],termination=['Measured release refinement; unapproved kinematic reference']))
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,measured_release_refinement=evidence,clips=[dict(clip=a.clip,metrics=metrics)]),indent=2));print('MEASURED_RELEASE_REFINED',a.clip,evidence,flush=True)


if __name__=='__main__':main()
