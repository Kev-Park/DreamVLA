"""Fit an otherwise unreachable grasp patch with planted-foot whole-body IK.

Use only after the recorded arm, waist and coherent-stance attempts fail.
Keep the independent scene, object, clock, root orientation, physical fingers
and motor commands fixed. Permit a small smooth pelvis-position adjustment with
compensating legs, constraining both foot frames in space. This is a kinematic
proposal, never a balance, native-contact or full-pickup certificate.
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


def frame_jacobian(model,body,dofs):
    P,A=np.zeros((2,3,model.m.nv));mj.mj_jacBody(model.m,model.d,P,A,body)
    # Registered qpos root translations are world coordinates. MuJoCo's free
    # joint linear axes are the model/world axes before registration.
    return np.c_[model.R.T,P[:,dofs]],np.c_[np.zeros((3,3)),A[:,dofs]]


def check_jacobian(model,q,obj,names,bodies,columns,dofs):
    step=1e-6;worst_p=worst_a=0.
    model.pose(q,obj,names,collisions=False)
    analytic={b:frame_jacobian(model,b,dofs) for b in bodies}
    for j,column in enumerate(columns):
        plus=q.copy();minus=q.copy();plus[column]+=step;minus[column]-=step
        model.pose(plus,obj,names,collisions=False)
        positions={b:model.d.xpos[b].copy() for b in bodies};rotations={b:model.d.xmat[b].reshape(3,3).copy() for b in bodies}
        model.pose(minus,obj,names,collisions=False)
        for b in bodies:
            p=(positions[b]-model.d.xpos[b])/(2*step)
            a=Rotation.from_matrix(rotations[b]@model.d.xmat[b].reshape(3,3).T).as_rotvec()/(2*step)
            worst_p=max(worst_p,float(abs(p-analytic[b][0][:,j]).max()))
            worst_a=max(worst_a,float(abs(a-analytic[b][1][:,j]).max()))
    assert max(worst_p,worst_a)<1e-5,(worst_p,worst_a)
    return dict(maximum_position_jacobian_error=worst_p,maximum_angular_jacobian_error=worst_a,central_difference_step=step,columns=len(columns),body_frames=len(bodies))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    previous=json.loads((a.candidate/'report.json').read_text());assert previous['complete'] and not previous['training_gate_passed']
    e=previous['evidence'];assert e['mode']=='earliest_patch' and e['stance_trials']
    assert e['maximum_wrist_target_error_m']>.0001 or e['maximum_wrist_target_angle_error_rad']>.001
    np.testing.assert_array_equal(e['root_translation_world_m'],np.zeros(3))
    source_bundle=Path(e['source_candidate_bundle_path']);assert digest(source_bundle)==e['source_candidate_bundle_sha256']
    source=json.loads(source_bundle.read_text());source_refs=Path(source['reference_dir'])
    b=json.loads((a.candidate/'bundle.json').read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text())
    clip=next(v for v in manifest['clips'] if v.get('grasp_patch_retarget')==e)
    parent_model=RegisteredModel(refs,clip);t,parent,O,names=parent_model.load()
    original_clip=next(v for v in json.loads((source_refs/'manifest.json').read_text())['clips'] if v['clip']==clip['clip'])
    model=RegisteredModel(source_refs,original_clip);ot,Q,oo,onames=model.load()
    np.testing.assert_array_equal(t,ot);np.testing.assert_array_equal(O,oo);assert names==onames
    desired=wrists(model,Q,O,names)
    rise=e['offset_rise_interval_s'];fall=e['return_interval_s']
    weight=smooth((t-rise[0])/(rise[1]-rise[0]))*(1-smooth((t-fall[0])/(fall[1]-fall[0])))
    axes=Rotation.from_quat(O[:,[4,5,6,3]]).as_matrix();shift=np.asarray(e['selected']['shift_object_axes_m'])
    side=e['side']
    for i,(position,basis) in enumerate(desired[side]):desired[side][i]=(position+model.R.T@(axes[i]@shift)*weight[i],basis)
    targets={model.m.body(s+'_wrist_yaw_link').id:v for s,v in desired.items()}
    feet=[model.m.body(s+'_ankle_roll_link').id for s in ['left','right']]
    for foot in feet:targets[foot]=[]
    for i in range(len(t)):
        model.pose(Q[i],O[i],names,collisions=False)
        for foot in feet:targets[foot].append((model.d.xpos[foot].copy(),model.d.xmat[foot].reshape(3,3).copy()))
    columns=np.r_[0,1,2,np.arange(7,36)];joint_ids=np.array([model.m.joint(n).id for n in names[:29]])
    dofs=model.m.jnt_dofadr[joint_ids];joint_ranges=model.m.jnt_range[joint_ids]
    widths=np.r_[.01,.01,.015,[.06 if j<12 else .04 if n.startswith('waist_') else .3 for j,n in enumerate(names[:29])]]
    regularization=np.r_[np.full(3,300.),[5. if j<12 else 3. if n.startswith('waist_') else .1 if 'shoulder' in n else .03 for j,n in enumerate(names[:29])]]
    rates=np.r_[np.full(3,.04),np.full(12,1.5),np.full(17,7.2)]
    editable=np.flatnonzero(weight>0);assert len(editable) and editable[0]>0 and editable[-1]<len(t)-1
    test_frame=editable[len(editable)//2]
    jacobian=check_jacobian(model,parent[test_frame],O[test_frame],names,list(targets),columns,dofs)
    result=parent.copy();history=[]
    for sweep in [1,-1]:
        filtered=gaussian_filter1d(result[:,columns],.12/np.median(np.diff(t)),axis=0,mode='nearest')
        order=editable if sweep==1 else editable[::-1]
        for i in order:
            neighbor=i-sweep;second=i-2*sweep
            prior=result[neighbor,columns].copy()
            if 0<=second<len(t):prior+=np.clip(result[neighbor,columns]-result[second,columns],-rates/30,rates/30)
            lo=Q[i,columns]-widths*weight[i];hi=Q[i,columns]+widths*weight[i]
            lo[3:]=np.maximum(lo[3:],joint_ranges[:,0]+1e-8);hi[3:]=np.minimum(hi[3:],joint_ranges[:,1]-1e-8)
            delta=np.maximum(rates*abs(t[i]-t[neighbor]),abs(Q[i,columns]-Q[neighbor,columns])+1e-7)
            lo=np.maximum(lo,result[neighbor,columns]-delta);hi=np.minimum(hi,result[neighbor,columns]+delta)
            for boundary in [editable[0]-1,editable[-1]+1]:
                if abs(i-boundary)==1:
                    edge=np.maximum(rates*abs(t[i]-t[boundary]),abs(Q[i,columns]-Q[boundary,columns])+1e-7)
                    lo=np.maximum(lo,Q[boundary,columns]-edge);hi=np.minimum(hi,Q[boundary,columns]+edge)
            assert (lo<hi).all()
            def value(v,jac=False):
                q=Q[i].copy();q[columns]=v;model.pose(q,O[i],names,collisions=False);rows=[]
                for body,values in targets.items():
                    position,basis=values[i]
                    if jac:
                        P,A=frame_jacobian(model,body,dofs);rows.extend([100000*P,-10000*A])
                    else:rows.extend([100000*(model.d.xpos[body]-position),10000*Rotation.from_matrix(basis@model.d.xmat[body].reshape(3,3).T).as_rotvec()])
                for scale,want in [(1.,Q[i,columns]),(.2,filtered[i]),(.4,prior)]:
                    rows.append(scale*np.diag(regularization) if jac else scale*regularization*(v-want))
                return np.vstack(rows) if jac else np.concatenate(rows)
            fit=least_squares(value,np.clip(result[i,columns],lo,hi),jac=lambda v:value(v,True),bounds=(lo,hi),max_nfev=100,ftol=1e-11,xtol=1e-11,gtol=1e-11)
            result[i,columns]=fit.x
        history.append(dict(sweep=sweep,maximum_pelvis_height_change_m=float(abs(result[:,2]-Q[:,2]).max()),maximum_pelvis_xy_change_m=float(np.linalg.norm(result[:,:2]-Q[:,:2],axis=1).max()),maximum_leg_joint_change_rad=float(abs(result[:,7:19]-Q[:,7:19]).max())))
        print('SUPPORTED_BODY_IK_SWEEP',history[-1],flush=True)
    immutable=[j for j in range(Q.shape[1]) if j not in columns]
    np.testing.assert_array_equal(result[:,immutable],Q[:,immutable]);np.testing.assert_array_equal(result[weight==0],Q[weight==0])
    errors={kind:dict(position_m=0.,angle_rad=0.) for kind in ['feet','wrists']}
    for i in range(len(t)):
        model.pose(result[i],O[i],names,collisions=False)
        for body,values in targets.items():
            kind='feet' if body in feet else 'wrists';position,basis=values[i]
            errors[kind]['position_m']=max(errors[kind]['position_m'],float(np.linalg.norm(model.d.xpos[body]-position)))
            errors[kind]['angle_rad']=max(errors[kind]['angle_rad'],float(Rotation.from_matrix(basis@model.d.xmat[body].reshape(3,3).T).magnitude()))
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';outrefs.mkdir();states=a.output/'states';states.mkdir()
    record=dict(method=__doc__,source_patch_report_sha256=digest(a.candidate/'report.json'),source_patch_bundle_sha256=digest(a.candidate/'bundle.json'),source_reference_sha256=clip['reference_sha256'],original_reference_sha256=original_clip['reference_sha256'],jacobian_check=jacobian,
                maximum_pelvis_height_deviation_m=.015,maximum_pelvis_xy_coordinate_deviation_m=.01,maximum_leg_joint_deviation_rad=.06,maximum_waist_deviation_rad=.04,maximum_arm_deviation_rad=.3,root_orientation_object_scene_fingers_motor_and_clock_fixed=True,initial_root_displacement_world_m=[0.,0.,0.],feet_constrained_to_original_source_frames=True,errors=errors,history=history,
                arm_waist_and_stance_failures=e,requires_full_native_and_visual_revalidation=True,generator_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    with np.load(refs/clip['reference']) as z:data={k:z[k].copy() for k in z.files}
    new=copy.deepcopy(manifest)
    for c in new['clips']:
        path=outrefs/c['reference']
        if c['clip']!=clip['clip']:path.symlink_to((refs/c['reference']).resolve());continue
        data.update(root_pose_wxyz=result[:,:7],body_joint_positions=result[:,7:36]);np.savez(path,**data)
        c.update(reference_sha256=digest(path),supported_body_patch=record)
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());b.pop('full_pickup_validation',None)
    (a.output/'bundle.json').write_text(json.dumps(b,indent=2));metrics={};cases=[]
    for label,values,folder in [('parent',parent,refs),('candidate',result,outrefs)]:
        path=states/(clip['clip']+'_'+label+'.npz');np.savez(path,time=t,qpos=values,object_pose_wxyz=O,joint_names=np.array(names));metrics[label]=audit(model,t,values,O,names,True)
        cases.append(dict(clip=clip['clip'],label=label,motion=int(clip['clip'][-2:]),data=path.name,data_sha256=digest(path),reference_dir=str(folder.resolve()),reference_manifest_sha256=digest(folder/'manifest.json'),kinematic_calibration=clip['kinematic_calibration'],termination=['Unqualified supported-body grasp-patch fitting; no policy']))
    (states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
    screen=all(v['position_m']<.0001 and v['angle_rad']<.001 for v in errors.values())
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,kinematic_target_screen_passed=screen,evidence=record,clips=[dict(clip=clip['clip'],metrics=metrics)]),indent=2))
    print('SUPPORTED_GRASP_PATCH_READY',clip['clip'],screen,errors,flush=True)


if __name__=='__main__':main()
