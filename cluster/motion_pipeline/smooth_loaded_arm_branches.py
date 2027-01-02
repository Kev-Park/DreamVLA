"""Smooth redundant arm configurations while retaining both wrist trajectories.

Video-frame wrist agreement can conceal millimeter-scale excursions when fast,
redundant joint configurations are interpolated between frames. Project a
temporally smooth arm initializer onto the existing wrist frames, in forward
and backward passes. Root, legs, waist, physical fingers, motor commands,
object, scene and clock remain exact. Report dense errors before fresh native
testing; this stage does not certify collision clearance or manipulation.
"""
import argparse,copy,json,subprocess
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest
from .repair_reference_support import wrists
from .retain_acquired_grasp import smooth
from .stance_lock import audit


def dense_wrist_errors(model,t,Q,O,names,targets,first,last):
    rows=[]
    for i in range(first,min(last,len(t)-1)):
        for u in [.25,.5,.75]:
            q=(1-u)*Q[i]+u*Q[i+1];obj=(1-u)*O[i]+u*O[i+1]
            q[3:7]/=np.linalg.norm(q[3:7]);obj[3:]/=np.linalg.norm(obj[3:])
            model.pose(q,obj,names,collisions=False)
            for side,values in targets.items():
                p0,A0=values[i];p1,A1=values[i+1]
                target=(1-u)*p0+u*p1
                basis=Rotation.from_rotvec(u*Rotation.from_matrix(A1@A0.T).as_rotvec()).as_matrix()@A0
                body=model.m.body(side+'_wrist_yaw_link').id
                rows.append(dict(time_s=float(t[i]+u*(t[i+1]-t[i])),side=side,
                                 position_error_m=float(np.linalg.norm(model.d.xpos[body]-target)),
                                 angle_error_rad=float(Rotation.from_matrix(basis@model.d.xmat[body].reshape(3,3).T).magnitude())))
    return dict(maximum_position_error_m=max([0.]+[v['position_error_m'] for v in rows]),
                maximum_angle_error_rad=max([0.]+[v['angle_error_rad'] for v in rows]),
                worst=sorted(rows,key=lambda v:v['position_error_m'],reverse=True)[:20],
                scope='Quarter-video-frame joint interpolation relative to the same source wrist poses; native integration and true swept collision are separate checks')


def project_smooth_arms(model,t,Q,O,names,targets,first,source_width=.35,include_waist=False,
                        *,free_end=False,waist_width=.04,arm_sides=None):
    """Project wrist frames. Keep the source endpoints unless the grasp lasts to the end."""
    sides=model.clip['active_hands'] if arm_sides is None else arm_sides
    assert sides and set(sides)<=set(targets)
    columns=np.array([7+j for j,n in enumerate(names[:29]) if (include_waist and n.startswith('waist_')) or any(n.startswith(s+'_') for s in sides) and any(v in n for v in ['shoulder','elbow','wrist'])])
    joints=np.array([model.m.joint(names[j-7]).id for j in columns]);dofs=model.m.jnt_dofadr[joints]
    ranges=model.m.jnt_range[joints];last=len(t)-1;result=Q.copy();history=[]
    waist=np.array([names[j-7].startswith('waist_') for j in columns]);widths=np.where(waist,waist_width,source_width);regularization=np.where(waist,10.,1.)
    for sweep in [1,-1]:
        filtered=gaussian_filter1d(result[:,columns],.12/np.median(np.diff(t)),axis=0,mode='nearest')
        weight=smooth((t-t[first-1])/.4)*(1-smooth((t-(t[-1]-.4))/.4))
        guide=Q[:,columns]+weight[:,None]*(filtered-Q[:,columns])
        order=range(first,last+int(free_end)) if sweep==1 else range(last-1,first-1,-1)
        for i in order:
            neighbor=i-sweep;second=i-2*sweep
            prediction=result[neighbor,columns].copy()
            if first-1<=second<len(t):prediction+=np.clip(result[neighbor,columns]-result[second,columns],-.08,.08)
            lo=np.maximum(ranges[:,0]+1e-8,Q[i,columns]-widths);hi=np.minimum(ranges[:,1]-1e-8,Q[i,columns]+widths)
            width=np.maximum(7.2*abs(t[i]-t[neighbor]),abs(Q[i,columns]-Q[neighbor,columns])+1e-7)
            lo=np.maximum(lo,result[neighbor,columns]-width);hi=np.minimum(hi,result[neighbor,columns]+width)
            # A held grasp has a prescribed final wrist pose, not a fixed
            # final arm configuration. Reuse the forward endpoint on return.
            for boundary in ([first-1] if free_end else [first-1,last]):
                if abs(i-boundary)==1:
                    edge=np.maximum(7.2*abs(t[i]-t[boundary]),abs(Q[i,columns]-Q[boundary,columns])+1e-7)
                    lo=np.maximum(lo,Q[boundary,columns]-edge);hi=np.minimum(hi,Q[boundary,columns]+edge)
            assert (lo<hi).all()
            def value(v,jacobian=False):
                q=Q[i].copy();q[columns]=v;model.pose(q,O[i],names,collisions=False);rows=[]
                for side,values in targets.items():
                    body=model.m.body(side+'_wrist_yaw_link').id;position,basis=values[i]
                    if jacobian:
                        P,A=np.zeros((2,3,model.m.nv));mj.mj_jacBody(model.m,model.d,P,A,body)
                        rows.extend([10000*P[:,dofs],-1000*A[:,dofs]])
                    else:rows.extend([10000*(model.d.xpos[body]-position),1000*Rotation.from_matrix(basis@model.d.xmat[body].reshape(3,3).T).as_rotvec()])
                for factor,target in [(1.,guide[i]),(2.,prediction),(.03,Q[i,columns])]:
                    rows.append(factor*np.diag(regularization) if jacobian else factor*regularization*(v-target))
                return np.vstack(rows) if jacobian else np.concatenate(rows)
            fit=least_squares(value,np.clip(result[i,columns],lo,hi),jac=lambda v:value(v,True),bounds=(lo,hi),max_nfev=65,ftol=1e-10,xtol=1e-10,gtol=1e-10)
            result[i,columns]=fit.x
        history.append(dict(sweep=sweep,maximum_source_joint_change_rad=float(abs(result[:,columns]-Q[:,columns]).max())))
        print('ARM_BRANCH_SWEEP',history[-1],flush=True)
    return result,history,columns


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['candidate','probe','audit','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True);a=p.parse_args()
    raw=json.loads((a.probe/'report.json').read_text());checked=json.loads(a.audit.read_text())
    assert raw['complete'] and checked['task_motion_screen_passed'] and digest(a.probe/'report.json')==checked['raw_report_sha256']
    case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data]
    assert digest(a.probe/a.case_data)==case['data_sha256']==checked['raw_data_sha256']
    bundle=json.loads((a.candidate/'bundle.json').read_text());refs=Path(bundle['reference_dir'])
    manifest=json.loads((refs/'manifest.json').read_text());clip=next(v for v in manifest['clips'] if v['clip']==a.clip)
    assert digest(refs/clip['reference'])==clip['reference_sha256']==case['reference_sha256']
    model=RegisteredModel(refs,clip);t,Q,O,names=model.load();targets=wrists(model,Q,O,names)
    with np.load(refs/clip['reference']) as z:data={k:z[k].copy() for k in z.files}
    columns=np.array([7+j for j,n in enumerate(names[:29]) if any(n.startswith(s+'_') for s in clip['active_hands']) and any(v in n for v in ['shoulder','elbow','wrist'])])
    joints=np.array([model.m.joint(names[j-7]).id for j in columns]);dofs=model.m.jnt_dofadr[joints]
    with np.load(a.probe/a.case_data) as z:
        hand=np.array([any(n.startswith(s+'_hand_') or n in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in clip['active_hands']) for n in raw['robot_contact_filter_bodies']])
        depth=np.maximum(0.,-z['native_contact_min_separation']);unsafe=(depth>np.where(hand,.003,.001)[None,:]).any(1)
        first_unsafe=float(z['time'][np.flatnonzero(unsafe)[0]]) if unsafe.any() else None
    anchor=float(clip['retained_native_grasp']['anchor_time_s'])
    start=anchor if first_unsafe is None or first_unsafe>=anchor else max(0.,first_unsafe-.75)
    ranges=model.m.jnt_range[joints];first=max(1,int(np.searchsorted(t,start,side='right')))
    last=len(t)-1;result=Q.copy();history=[]
    result,history,columns=project_smooth_arms(model,t,Q,O,names,targets,first)
    np.testing.assert_array_equal(result[:first],Q[:first]);np.testing.assert_array_equal(result[-1],Q[-1])
    immutable=[j for j in range(Q.shape[1]) if j not in columns];np.testing.assert_array_equal(result[:,immutable],Q[:,immutable])
    errors=[]
    for i in range(first,last):
        model.pose(result[i],O[i],names,collisions=False)
        for side,values in targets.items():
            body=model.m.body(side+'_wrist_yaw_link').id;p0,A0=values[i]
            errors.append((float(np.linalg.norm(model.d.xpos[body]-p0)),float(Rotation.from_matrix(A0@model.d.xmat[body].reshape(3,3).T).magnitude())))
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir()
    release=int(np.searchsorted(t,clip['contact_release_evidence']['finger_opening_interval_frames'][0]/30))
    evidence=dict(method=__doc__,source_native_sha256=digest(a.probe/a.case_data),source_audit_sha256=digest(a.audit),source_reference_sha256=clip['reference_sha256'],
                  source_candidate_bundle=str((a.candidate/'bundle.json').resolve()),source_probe=str(a.probe.resolve()),source_case=a.case_data,
                  original_acquisition_fixed_through_s=float(t[first-1]),maximum_body_joint_change_rad=float(abs(result[:,columns]-Q[:,columns]).max()),
                  first_source_native_limit_violation_s=first_unsafe,retained_grasp_anchor_time_s=anchor,acquisition_scope_extended=bool(start<anchor),
                  maximum_video_frame_wrist_error_m=max(v[0] for v in errors),maximum_video_frame_wrist_rotation_error_rad=max(v[1] for v in errors),
                  dense_loaded_wrist_errors={label:dense_wrist_errors(model,t,values,O,names,targets,first-1,release) for label,values in [('parent',Q),('candidate',result)]},
                  waist_root_legs_fingers_motor_object_scene_and_clock_unchanged=True,forward_backward_history=history,fresh_native_required=True,
                  generator_sha256=digest(Path(__file__)),generator_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    new=copy.deepcopy(manifest)
    for c in new['clips']:
        path=outrefs/c['reference']
        if c['clip']!=a.clip:path.symlink_to((refs/c['reference']).resolve());continue
        data['body_joint_positions']=result[:,7:36];np.savez(path,**data);c.update(reference_sha256=digest(path),arm_branch_smoothing=evidence)
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));bundle['reference_dir']=str(outrefs.resolve());bundle.pop('full_pickup_validation',None)
    bundle['pickup_probe']=dict(profiles=[dict(label='branch_smooth_zero_repeat'+str(i),parameters=[0.]*8,ramp=False,playback_rate=1.) for i in range(32)])
    (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2));metrics={};cases=[]
    for label,values in [('parent',Q),('candidate',result)]:
        path=states/(a.clip+'_'+label+'.npz');np.savez(path,time=t,qpos=values,object_pose_wxyz=O,joint_names=np.array(names));metrics[label]=audit(model,t,values,O,names,True)
        paired=refs if label=='parent' else outrefs
        cases.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=path.name,data_sha256=digest(path),reference_dir=str(paired.resolve()),reference_manifest_sha256=digest(paired/'manifest.json'),kinematic_calibration=clip['kinematic_calibration'],termination=['Unqualified arm branch smoothing; no policy']))
    (states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,kinematic_target_screen_passed=evidence['maximum_video_frame_wrist_error_m']<.0001 and evidence['maximum_video_frame_wrist_rotation_error_rad']<.001,evidence=evidence,clips=[dict(clip=a.clip,metrics=metrics)]),indent=2))
    print('ARM_BRANCH_SMOOTH_COMPLETE',a.clip,evidence['dense_loaded_wrist_errors'],flush=True)


if __name__=='__main__':main()
