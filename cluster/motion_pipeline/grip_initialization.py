"""Read an explicitly unqualified geometric grasp initialization.

This exchanges a pose and motor proposal, never a native retention certificate.
The ordinary complete-motion physics gate must independently validate it.
"""
import json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest


def motor_export_physical_source(data,clip,target_sha256):
    """Use a freshly fitted physical channel, never an older motor waveform."""
    physical=data.get('finger_physical_joint_positions')
    if physical is None:return data['finger_joint_positions'].copy(),None
    fit=clip.get('supported_grasp_fit')
    if fit:
        assert fit['current_grasp_targets_sha256']==target_sha256
        assert not clip.get('finger_motor_reference'),'An attributed current motor export may not be applied twice'
        return physical.copy(),dict(source='Attributed supported fit physical channel',
            source_targets_sha256=target_sha256,
            superseded_historical_motor_maximum_difference_rad=float(abs(data['finger_joint_positions']-physical).max()),
            historical_motor_not_added_to_new_proposal=True)
    np.testing.assert_array_equal(data['finger_joint_positions'],physical)
    return physical.copy(),None


def read(path, names, clip):
    path=Path(path);doc=json.loads(path.read_text())
    assert doc['schema']=='geometric_grip_initialization_v1' and doc['clip']==clip
    assert doc['qualified'] is False
    file=Path(doc['state_file']);assert file.is_absolute() and digest(file)==doc['state_sha256']
    with np.load(file,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['joint_names'],names)
        q=z['qpos'].copy();obj=z['object_pose_wxyz'].copy();command=z['finger_target'].copy()
    assert q.shape==(1,7+len(names)) and obj.shape==(1,7) and command.shape==(14,)
    assert all(np.isfinite(v).all() for v in [q,obj,command])
    np.testing.assert_allclose(np.linalg.norm(q[:,3:7],axis=1),1.,atol=1.e-5)
    np.testing.assert_allclose(np.linalg.norm(obj[:,3:7],axis=1),1.,atol=1.e-5)
    case=dict(data=str(file),data_sha256=digest(file),source_kind='unqualified_geometric_initialization',
              qualified=False,required_contact_digits=doc['required_contact_digits'])
    if doc.get('measured_loaded_contact_reference'):case['measured_loaded_contact_reference']=doc['measured_loaded_contact_reference']
    return doc,case,q[0],obj[0],q[0,36:].copy(),command


def fit_contact_scale(model,pose,obj,names,deltas,rotations=None,*,waist_bound_rad=None,initial_guess=None):
    """Move wrists by attributed contact-surface size differences, fingers fixed."""
    import mujoco as mj
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    model.pose(pose,obj,names,collisions=False);goals={}
    for side,delta in deltas.items():
        body=model.m.body(side+'_wrist_yaw_link').id
        basis=model.R@model.d.xmat[body].reshape(3,3)
        goals[side]=(model.R@model.d.xpos[body]+model.t+delta,(rotations[side] if rotations else np.eye(3))@basis)
    selected=[j for j,n in enumerate(names[:29]) if any(n.startswith(s+'_') for s in deltas) and any(k in n for k in ['shoulder','elbow','wrist'])]
    if waist_bound_rad is not None:
        assert 0.<waist_bound_rad<=.18
        selected.extend(j for j,n in enumerate(names[:29]) if n.startswith('waist_'))
    cols=7+np.array(selected);joints=np.array([model.m.joint(names[j]).id for j in selected]);dofs=model.m.jnt_dofadr[joints];lo,hi=model.m.jnt_range[joints].T;prior=pose[cols].copy()
    lo=lo.copy();hi=hi.copy()
    if waist_bound_rad is not None:
        for k,j in enumerate(selected):
            if names[j].startswith('waist_'):lo[k]=max(lo[k],prior[k]-waist_bound_rad);hi[k]=min(hi[k],prior[k]+waist_bound_rad)
    def value(v,jac=False):
        q=pose.copy();q[cols]=v;model.pose(q,obj,names,collisions=False);rows=[]
        for side,(p,B) in goals.items():
            body=model.m.body(side+'_wrist_yaw_link').id
            if jac:
                P,A=np.zeros((2,3,model.m.nv));mj.mj_jacBody(model.m,model.d,P,A,body);rows.extend([1000*model.R@P[:,dofs],100*B.T@model.R@A[:,dofs]])
            else:rows.extend([1000*(model.R@model.d.xpos[body]+model.t-p),100*Rotation.from_matrix(B.T@model.R@model.d.xmat[body].reshape(3,3)).as_rotvec()])
        rows.append(np.eye(len(v))*.001 if jac else .001*(v-prior));return np.vstack(rows) if jac else np.concatenate(rows)
    if max(np.linalg.norm(d) for d in deltas.values())>1.e-6 or rotations is not None:
        seed=prior if initial_guess is None else np.asarray(initial_guess)[cols]
        fit=least_squares(value,np.clip(seed,lo+1.e-9,hi-1.e-9),jac=lambda v:value(v,True),bounds=(lo,hi),max_nfev=100,ftol=1.e-10,xtol=1.e-10,gtol=1.e-10)
        pose=pose.copy();pose[cols]=fit.x
    model.pose(pose,obj,names,collisions=False);errors=[]
    for side,(p,B) in goals.items():
        body=model.m.body(side+'_wrist_yaw_link').id;errors.append(dict(side=side,position_m=float(np.linalg.norm(model.R@model.d.xpos[body]+model.t-p)),orientation_rad=float(Rotation.from_matrix(B.T@model.R@model.d.xmat[body].reshape(3,3)).magnitude())))
    assert max(v['position_m'] for v in errors)<1.e-4 and max(v['orientation_rad'] for v in errors)<1.e-3,errors
    return pose,errors


def rigid_grip_translation(model,pose,obj,names,digits):
    """Try rigid wrist translation before changing an observed loaded hand."""
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation
    attempts=[];deltas={};rotations={}
    for side in digits:
        best=np.zeros(3);clear=False
        def gaps(delta):
            ghost=np.asarray(obj).copy();ghost[:3]-=delta
            model.pose(pose,ghost,names,collisions=False)
            return {d:model.gaps(model.hands[side][d])['gap_m'] for d in ['thumb','index','middle','palm']}
        def constraints(delta):
            values=gaps(delta)
            return 100*np.r_[[g-.00015 for g in values.values()],[.002999-values[d] for d in digits[side]]]
        for bound in [.002,.005,.02]:
            fit=minimize(lambda v:float(v@v)/bound**2,np.clip(best,-bound,bound),method='SLSQP',bounds=[(-bound,bound)]*3,
                constraints=[dict(type='ineq',fun=constraints)],options=dict(maxiter=100,ftol=1e-12,eps=1e-7))
            best=fit.x;values=gaps(best)
            clear=bool(np.isfinite(best).all() and min(values.values())>=.00005 and max(values[d] for d in digits[side])<=.003)
            attempts.append(dict(side=side,axis_bound_m=bound,translation_world_m=best.tolist(),object_digit_gaps_m=values,converged=bool(fit.success),geometry_clear=clear))
            if clear:break
        rotation=np.eye(3)
        if not clear:
            model.pose(pose,obj,names,collisions=False)
            body=model.m.body(side+'_wrist_yaw_link').id;wrist=model.R@model.d.xpos[body]+model.t
            source_rotation=Rotation.from_quat(np.asarray(obj)[[4,5,6,3]])
            def rigid_gaps(v):
                inverse=Rotation.from_rotvec(-v[3:]);ghost=np.asarray(obj,dtype=float).copy()
                ghost[:3]=wrist+inverse.apply(ghost[:3]-wrist-v[:3]);ghost[3:]=(inverse*source_rotation).as_quat()[[3,0,1,2]]
                model.pose(pose,ghost,names,collisions=False)
                return {d:model.gaps(model.hands[side][d])['gap_m'] for d in ['thumb','index','middle','palm']}
            def rigid_constraints(v):
                values=rigid_gaps(v)
                return 100*np.r_[[g-.00015 for g in values.values()],[.002999-values[d] for d in digits[side]]]
            for bound,angle in [(.002,.01),(.005,.05),(.02,.25)]:
                scale=np.r_[np.full(3,bound),np.full(3,angle)]
                seeds=[np.r_[np.clip(best,-bound,bound),np.zeros(3)]]
                seeds.extend(np.r_[np.zeros(3),sign*.75*angle*np.eye(3)[axis]] for axis in range(3) for sign in [-1.,1.])
                for seed in seeds:
                    fit=minimize(lambda v:float(np.sum((v/scale)**2)),seed,method='SLSQP',bounds=list(zip(-scale,scale)),constraints=[dict(type='ineq',fun=rigid_constraints)],options=dict(maxiter=100,ftol=1e-12,eps=1e-7))
                    values=rigid_gaps(fit.x);clear=bool(np.isfinite(fit.x).all() and min(values.values())>=.00005 and max(values[d] for d in digits[side])<=.003)
                    attempts.append(dict(side=side,axis_bound_m=bound,rotation_axis_bound_rad=angle,translation_world_m=fit.x[:3].tolist(),rotation_world_rotvec_rad=fit.x[3:].tolist(),object_digit_gaps_m=values,converged=bool(fit.success),geometry_clear=clear))
                    if clear:best=fit.x[:3].copy();rotation=Rotation.from_rotvec(fit.x[3:]).as_matrix();break
                if clear:break
        if not clear:return None,attempts
        deltas[side]=best.copy();rotations[side]=rotation
    result,ik=fit_contact_scale(model,pose.copy(),obj,names,deltas,rotations)
    np.testing.assert_array_equal(result[36:],pose[36:])
    model.pose(result,obj,names)
    values={s:{d:model.gaps(model.hands[s][d])['gap_m'] for d in ['thumb','index','middle','palm']} for s in digits}
    hands={int(model.m.geom_bodyid[g]) for s in digits for group in model.hands[s].values() for g in group}
    self_depth=max([0.]+[h['depth_m'] for h in model.collisions() if h['category']=='robot_robot' and all(model.m.body(n).id in hands for n in h['bodies'])])
    clear=min(g for row in values.values() for g in row.values())>=.00005 and max(values[s][d] for s in digits for d in digits[s])<=.003 and self_depth<=1e-6
    attempts.append(dict(exact_post_IK_geometry_clear=bool(clear),ik=ik,hand_self_depth_m=self_depth))
    if not clear:return None,attempts
    return (result,dict(implementation_sha256=digest(Path(__file__)),method='Rigid world-wrist pose projection with bitwise fixed physical fingers before any finger reshaping; translation-only first, then bounded rotation starts',maximum_joint_change_rad=float(abs(result[7:]-pose[7:]).max()),maximum_physical_finger_change_rad=0.,object_digit_gaps_m=values,retained_attributed_contact_digits=digits,source_attributed_contact_digits=digits,physical_fingers_bitwise_preserved=True,absolute_native_motor_commands_preserved=True,source_preload_preserved=True,wrist_changes={s:dict(translation_m=float(np.linalg.norm(v)),rotation_rad=float(Rotation.from_matrix(rotations[s]).magnitude())) for s,v in deltas.items()},rigid_translation_attempts=attempts,qualified=False)),attempts


def refit_contact_patches(model,pose,obj,names,guides,digits,bias,preserve_native_commands=False,absolute_native_command=None,diagnostic_output=None,projection_checkpoint=None):
    """Reuse geometric patch/normal fitting and preserve motor-minus-pose preload."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from .native_hand_bounds import planning_bounds
    pose=np.asarray(pose,dtype=np.float64).copy()
    if preserve_native_commands:
        assert absolute_native_command is not None
        native_command=np.asarray(absolute_native_command).copy();assert native_command.shape==(14,)
    else:native_command=pose[36:]+bias
    rigid_attempts=[]
    if preserve_native_commands and projection_checkpoint is None:
        rigid,rigid_attempts=rigid_grip_translation(model,pose,obj,names,digits)
        if diagnostic_output is not None:
            (diagnostic_output/'rigid_translation_diagnostic.json').write_text(json.dumps(dict(accepted=False,training_gate_passed=False,attempts=rigid_attempts,geometry_clear=rigid is not None),indent=2))
        if rigid is not None:
            result,evidence=rigid
            from .native_hand_bounds import planning_bounds
            command_bounds=planning_bounds(model,names[29:])
            assert (native_command>=command_bounds[:,0]-1e-6).all() and (native_command<=command_bounds[:,1]+1e-6).all()
            return result,native_command,evidence
    selected=[j for j,n in enumerate(names) if any(n.startswith(s+'_') for s in digits) and any(k in n for k in ['shoulder','elbow','wrist','_hand_'])]
    cols=7+np.array(selected);joints=np.array([model.m.joint(names[j]).id for j in selected]);lo=np.maximum(model.m.jnt_range[joints,0],pose[cols]-.25);hi=np.minimum(model.m.jnt_range[joints,1],pose[cols]+.25);prior=pose[cols].copy()
    commands=planning_bounds(model,names[29:]);physical_finger_bounds={}
    for k,j in enumerate(selected):
        if j>=29:
            offset=0. if preserve_native_commands else bias[j-29]
            lo[k]=max(lo[k],commands[j-29,0]-offset);hi[k]=min(hi[k],commands[j-29,1]-offset)
            physical_finger_bounds[k]=(max(model.m.jnt_range[joints[k],0],commands[j-29,0]-offset),min(model.m.jnt_range[joints[k],1],commands[j-29,1]-offset))
            if preserve_native_commands:
                lo[k]=max(lo[k],prior[k]-.05);hi[k]=min(hi[k],prior[k]+.05)
    assert (hi>lo).all();O=Rotation.from_quat(obj[[4,5,6,3]]).as_matrix();retention=np.array([(20. if preserve_native_commands else .15) if '_hand_' in names[j] else .4 for j in selected])
    model.pose(pose,obj,names,collisions=False)
    wrists={s:(model.m.body(s+'_wrist_yaw_link').id,model.d.xpos[model.m.body(s+'_wrist_yaw_link').id].copy(),model.d.xmat[model.m.body(s+'_wrist_yaw_link').id].reshape(3,3).copy()) for s in digits}
    def residual(v):
        q=pose.copy();q[cols]=v;model.pose(q,obj,names,collisions=False);rows=[]
        for side in digits:
            for digit in ['thumb','index','middle','palm']:rows.append(300*min(0.,model.gaps(model.hands[side][digit])['gap_m']-.0001))
        for g in guides:
            b=model.m.body(g['body']).id;B=model.R@model.d.xmat[b].reshape(3,3);point=model.R@model.d.xpos[b]+model.t+B@np.array(g['hand_point_body']);normal=O@np.array(g['normal_object']);want=obj[:3]+O@np.array(g['object_point'])-.0002*normal;W=2*np.eye(3)+100*np.outer(normal,normal)
            # Digit proximity alone can switch to another face/rail after a
            # large finger reshaping. Retain the attributed contact patch as a
            # soft spatial prior for identity transfers too. Exact clearance
            # remains hard; the proxy patch is not measured ground truth.
            rows.extend(W@(point-want))
            rows.extend((.5 if preserve_native_commands else 2.)*(B@np.array(g['normal_body'])-normal))
        if preserve_native_commands:
            for b,p,B in wrists.values():
                rows.extend(1000*(model.d.xpos[b]-p));rows.extend(10*Rotation.from_matrix(model.d.xmat[b].reshape(3,3)@B.T).as_rotvec())
        return np.r_[rows,retention*(v-prior)]
    # Restore a useful contact/clearance seed before the hard projection. A
    # loaded measured pose starts infeasible by its native contact deflection;
    # asking SLSQP to restore all patch and wrist constraints from it directly
    # can stall. Identity proposals retain the strong wrist penalty above and
    # still keep the recorded absolute motor command bitwise unchanged.
    fit=least_squares(residual,np.clip(prior,lo+1.e-9,hi-1.e-9),bounds=(lo,hi),max_nfev=100,diff_step=1.e-4)
    soft_seed=fit.x.copy();value=soft_seed.copy();evaluations=fit.nfev
    # A soft patch fit can leave a few tenths of a millimeter of intersection,
    # or introduce unused-thumb self contact. Such endpoints cannot seed a
    # collision-free acquisition path. Project onto explicit clearance and
    # contact-proximity inequalities, retaining the same commandable bounds.
    from scipy.optimize import minimize
    import mujoco as mj
    hand_bodies={int(model.m.geom_bodyid[g]) for side in digits for group in model.hands[side].values() for g in group}
    self_pairs=set();projection=[];first_outer=0;resume_evidence=None
    if projection_checkpoint is not None:
        checkpoint=Path(projection_checkpoint);receipt=json.loads(checkpoint.with_suffix('.json').read_text())
        assert preserve_native_commands and receipt['checkpoint_sha256']==digest(checkpoint)
        with np.load(checkpoint) as z:
            np.testing.assert_array_equal(z['source_qpos'][0],pose)
            np.testing.assert_array_equal(z['object_pose_wxyz'][0],obj)
            np.testing.assert_array_equal(z['joint_names'],names)
            np.testing.assert_array_equal(z['selected_columns'],cols)
            np.testing.assert_array_equal(z['finger_target'],native_command)
            value=z['qpos'][0,cols].copy()
        projection=list(receipt['projection_history']);first_outer=len(projection)-1
        assert 0<=first_outer<6
        resume_evidence=dict(path=str(checkpoint.resolve()),sha256=digest(checkpoint),source_arrays_bitwise_verified=True,qualification_inherited=False)
    def discover(v):
        q=pose.copy();q[cols]=v;model.pose(q,obj,names)
        for hit in model.d.contact:
            if hit.dist<.001 and all(int(model.m.geom_bodyid[g]) in hand_bodies for g in [hit.geom1,hit.geom2]):self_pairs.add((int(hit.geom1),int(hit.geom2)))
    for outer in range(first_outer,6 if preserve_native_commands else 4):
        translation_limit,rotation_limit=(.002,.01) if outer<2 else (.005,.05) if outer<4 else (.02,.25)
        if preserve_native_commands and outer>=4:
            for k,(lower,upper) in physical_finger_bounds.items():lo[k],hi[k]=lower,upper
        if preserve_native_commands and outer in (2,4) and not (projection_checkpoint is not None and outer==first_outer):value=soft_seed.copy()
        discover(value);pairs=sorted(self_pairs)
        def constraints(v):
            q=pose.copy();q[cols]=v;model.pose(q,obj,names,collisions=False);rows=[]
            for side in digits:
                observed=[]
                for digit in ['thumb','index','middle','palm']:
                    gap=model.gaps(model.hands[side][digit])['gap_m'];rows.append(gap-.00015)
                    if digit in digits[side]:observed.append(gap)
                # Keep a micron of optimizer headroom inside the unchanged
                # 3 mm independent pad-proximity screen. Hinge restoration
                # can otherwise finish a few picometers outside that bound.
                rows.extend(.002999-gap for gap in observed)
            rows.extend(mj.mj_geomDistance(model.m,model.d,a,b,.1,None)-.0001 for a,b in pairs)
            if preserve_native_commands:
                for b,p,B in wrists.values():
                    rows.extend([translation_limit-np.linalg.norm(model.d.xpos[b]-p),rotation_limit-np.linalg.norm(Rotation.from_matrix(model.d.xmat[b].reshape(3,3)@B.T).as_rotvec())])
            return 100*np.array(rows)
        def objective(v):
            r=residual(v);return .5*float(r@r)
        result=minimize(objective,value,method='SLSQP',bounds=list(zip(lo,hi)),
                        constraints=[dict(type='ineq',fun=constraints)],options=dict(maxiter=100,ftol=1.e-10,eps=1.e-6))
        value=result.x;restoration=None
        if preserve_native_commands and constraints(value).min()<0.:
            # Restore inequality feasibility separately from the pose-fitting
            # objective. A stalled SQP status is not evidence of infeasibility;
            # the same independent exact-geometry screen remains authoritative.
            repair=least_squares(lambda v:np.r_[1000*np.minimum(0.,constraints(v)),.001*(v-prior)],
                                 np.clip(value,lo+1.e-9,hi-1.e-9),bounds=(lo,hi),max_nfev=150,
                                 diff_step=1.e-4,ftol=1.e-11,xtol=1.e-11,gtol=1.e-11)
            if constraints(repair.x).min()>constraints(value).min():value=repair.x.copy()
            restoration=dict(evaluations=repair.nfev,converged=bool(repair.success),minimum_constraint=float(constraints(value).min()),qualification_inherited=False)
        minimum=float(constraints(value).min());before=len(self_pairs);discover(value)
        hand_gaps={s:{d:model.gaps(model.hands[s][d])['gap_m'] for d in ['thumb','index','middle','palm']} for s in digits}
        self_gap=min([1.]+[float(mj.mj_geomDistance(model.m,model.d,a,b,.1,None)) for a,b in self_pairs])
        clear=bool(np.isfinite(value).all() and np.isfinite(minimum) and min(g for v in hand_gaps.values() for g in v.values())>=.00005
                   and all(hand_gaps[s][d]<=.003 for s in digits for d in digits[s]) and self_gap>=.00005)
        if preserve_native_commands:
            clear=clear and all(np.linalg.norm(model.d.xpos[b]-p)<=translation_limit+1.e-8 and np.linalg.norm(Rotation.from_matrix(model.d.xmat[b].reshape(3,3)@B.T).as_rotvec())<=rotation_limit+1.e-8 for b,p,B in wrists.values())
        projection.append(dict(iterations=result.nit,converged=bool(result.success),feasibility_restoration=restoration,minimum_optimization_constraint_m=minimum/100,new_self_pairs=len(self_pairs)-before,
            exact_geometry_screen=dict(minimum_object_gap_m=min(g for v in hand_gaps.values() for g in v.values()),minimum_self_gap_m=self_gap,required_contact_maximum_gap_m=max(hand_gaps[s][d] for s in digits for d in digits[s]),contact_rule='Retain every attributed loaded pad; native validation still required',passed=clear),
            optimization_clearance_target_m=.00015,positive_clearance_acceptance_m=.00005,native_qualification_inherited=False,
            identity_wrist_limits=dict(translation_m=translation_limit,rotation_rad=rotation_limit) if preserve_native_commands else None))
        if resume_evidence:projection[-1]['initialization_checkpoint']=resume_evidence
        projection[-1]['physical_finger_full_native_range']=bool(preserve_native_commands and outer>=4)
        projection[-1]['physical_finger_local_bound_rad']=None if preserve_native_commands and outer>=4 else .05 if preserve_native_commands else .25
        projection[-1]['physical_finger_prior_weight']=20. if preserve_native_commands else .15
        if diagnostic_output is not None:
            checkpoint=pose.copy();checkpoint[cols]=value
            np.savez(diagnostic_output/'projection_checkpoint.npz',qpos=checkpoint[None],source_qpos=pose[None],object_pose_wxyz=np.asarray(obj)[None],joint_names=np.array(names),finger_target=native_command,selected_columns=cols,low=lo,high=hi)
            (diagnostic_output/'projection_checkpoint.json').write_text(json.dumps(dict(optimizer_complete=False,accepted=False,training_gate_passed=False,source_motor_preserved=preserve_native_commands,projection_history=projection,object_digit_gaps_m=hand_gaps,checkpoint_sha256=digest(diagnostic_output/'projection_checkpoint.npz')),indent=2))
        if clear and len(self_pairs)==before:break
    if not clear or len(self_pairs)!=before:raise ValueError('No clear contact-preserving grasp endpoint within attributed bounds: '+str(projection))
    out=pose.copy();out[cols]=value;command=native_command.copy() if preserve_native_commands else out[36:]+bias
    if preserve_native_commands:
        fixed=[j for j in range(len(out)) if j not in cols];np.testing.assert_array_equal(out[fixed],pose[fixed]);np.testing.assert_array_equal(command,absolute_native_command)
    assert (command>=commands[:,0]-1.e-6).all() and (command<=commands[:,1]+1.e-6).all()
    model.pose(out,obj,names);gaps={s:{d:model.gaps(model.hands[s][d])['gap_m'] for d in ['thumb','index','middle','palm']} for s in digits}
    wrist_changes={s:dict(translation_m=float(np.linalg.norm(model.d.xpos[b]-p)),rotation_rad=float(np.linalg.norm(Rotation.from_matrix(model.d.xmat[b].reshape(3,3)@B.T).as_rotvec()))) for s,(b,p,B) in wrists.items()}
    return out,command,dict(implementation_sha256=digest(Path(__file__)),rigid_translation_attempts=rigid_attempts,contact_patch_location_prior='Soft force-attributed geometric witness in world space; not native measured contact point',evaluations=evaluations,maximum_joint_change_rad=float(abs(value-prior).max()),object_digit_gaps_m=gaps,clearance_projection=projection,
        retained_attributed_contact_digits={s:[d for d in digits[s] if gaps[s][d]<=.003] for s in digits},source_attributed_contact_digits=digits,
        source_preload_preserved=not preserve_native_commands,absolute_native_motor_commands_preserved=preserve_native_commands,object_relative_wrist_frames_preserved=all(v['translation_m']<1.e-9 and v['rotation_rad']<1.e-9 for v in wrist_changes.values()),wrist_changes=wrist_changes,
        identity_transfer_wrist_limits=dict(translation_m=translation_limit,rotation_rad=rotation_limit) if preserve_native_commands else None,
        physical_target_scope='Clear nominal physical pose; loaded native fingers may deflect under contact and must be audited independently',qualified=False)


def main():
    """Extract one attributed unsupported native pose as a NEW hypothesis."""
    import argparse
    from scipy.spatial.transform import Rotation
    from .reference_diagnostics import RegisteredModel,object_frame_bounds
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['native-search','references','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--case-data',required=True);p.add_argument('--clip',required=True)
    p.add_argument('--projection-checkpoint',type=Path,help='Resume an unaccepted projection only after bitwise verification of its source pose, object, joint order and native commands')
    p.add_argument('--target-clips',nargs='+',required=True);a=p.parse_args()
    report_file=a.native_search/'report.json';r=json.loads(report_file.read_text())
    assert r['complete'] and r['search_complete'] and r['protocol']=='hold'
    assert not r.get('prescribed_body_constraint_diagnostic')
    assert r['articulation_kinematics_flushed_before_step']
    cases=r['cases']+r.get('archived_hypotheses',[])+r.get('acquisition_cases',[])
    rows=[v for v in cases if v['clip']==a.clip and v['data']==a.case_data];assert rows
    case=rows[0];file=a.native_search/case['data'];assert digest(file)==case['data_sha256']
    acquired=case.get('native_acquisition_initialized_open',False)
    if acquired:
        assert case['native_acquisition_hand_screen_passed'] and case['retained_fraction']>=.95 and case['required_hand_contact_fraction']>=.98,'Acquisition cannot supply an attributed grip until its entire native hand path, retention and required contacts pass'
    assets=Path(r['assets_path']);assert digest(assets)==r['assets_sha256']
    src_refs=Path(json.loads(assets.read_text())['reference_dir'])
    source=next(c for c in json.loads((src_refs/'manifest.json').read_text())['clips'] if c['clip']==a.clip)
    model=RegisteredModel(src_refs,source)
    with np.load(file,allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
    if acquired:data['finger_target']=data['finger_target_applied'][-1].copy()
    names=data['joint_names'].tolist();parts=r['object_contact_filter_bodies']
    force=np.linalg.norm(data['object_hand_contact_force'],axis=-1);options=[]
    for i in np.flatnonzero(data['time']>=.5):
        drop=max(0.,float(data['expected_object_pose_wxyz'][i,2]-data['object_pose_wxyz'][i,2]))
        if drop>=.1 or r['initial_fixture_floor_clearance_m'][a.clip]-drop<=.15:continue
        model.pose(data['qpos'][i],data['object_pose_wxyz'][i],names)
        hits=model.collisions();hand=lambda b:'_hand_' in b or b.endswith('_wrist_yaw_link')
        if max([0.]+[h['depth_m'] for h in hits if h['category']=='object_robot' and any(hand(b) for b in h['bodies'])])>.003:continue
        if max([0.]+[h['depth_m'] for h in hits if h['category']=='robot_robot' and all(hand(b) for b in h['bodies'])])>.001:continue
        digits={}
        for side in source['active_hands']:
            digits[side]=[]
            for digit in ['thumb','index','middle','palm']:
                ids=[j for j,n in enumerate(parts) if (n==side+'_wrist_yaw_link' if digit=='palm' else n.startswith(side+'_hand_'+digit+'_'))]
                if ids and force[i,ids].sum()>.1 and model.gaps(model.hands[side][digit])['gap_m']<=.003:digits[side].append(digit)
        if not all(digits.values()):continue
        v=data['object_velocity'][i];score=float(np.linalg.norm(v[:3])+.05*np.linalg.norm(v[3:]))
        options.append((score,i,digits))
    if not options:raise ValueError('No attributed unsupported two-hand near-contact state within existing geometry limits; no hypothesis exported')
    score,i,digits=min(options,key=lambda v:v[0]);q=data['qpos'][i];obj=data['object_pose_wxyz'][i]
    model.pose(q,obj,names,collisions=False);Rs=Rotation.from_quat(obj[[4,5,6,3]])
    source_bounds=object_frame_bounds(model,obj);source_anchor=obj[:3]+Rs.apply(source_bounds.mean(0));source_contacts={}
    for side,participating in digits.items():
        points=[np.array(model.gaps(model.hands[side][digit])['witness_world'])[1] for digit in participating]
        source_contacts[side]=Rs.inv().apply(np.mean(points,axis=0)-source_anchor)
    manifest=json.loads((a.references/'manifest.json').read_text());a.output.mkdir(parents=True,exist_ok=False);results=[]
    for name in a.target_clips:
        target=next(c for c in manifest['clips'] if c['clip']==name);m=RegisteredModel(a.references,target)
        _,Q,O,target_names=m.load();assert target_names==names;m.pose(Q[0],O[0],names,collisions=False)
        target_bounds=object_frame_bounds(m,O[0]);Rt=Rotation.from_quat(O[0,[4,5,6,3]]);C=Rt*Rs.inv();anchor=O[0,:3]+Rt.apply(target_bounds.mean(0));scale=(target_bounds[1]-target_bounds[0])/(source_bounds[1]-source_bounds[0])
        pose=q.copy();pose[:3]=anchor+C.apply(q[:3]-source_anchor);pose[3:7]=(C*Rotation.from_quat(q[[4,5,6,3]])).as_quat()[[3,0,1,2]]
        deltas={side:Rt.apply((scale-1.)*point) for side,point in source_contacts.items()}
        pose,ik=fit_contact_scale(m,pose,O[0],names,deltas);np.testing.assert_array_equal(pose[36:],q[36:])
        command=data['finger_target'].copy();patch_refit=None
        from .measured_grasp_patches import extract
        data['object_robot_force']=data['object_hand_contact_force']
        guides,guide_audit=extract(model,data,i,names,parts,digits,source_bounds,target_bounds)
        assert all(any(g['side']==s and g['digit']==d for g in guides) for s,ds in digits.items() for d in ds),'Missing force-attributed patch for object-size transfer'
        identity=bool(np.allclose(scale,1.,atol=1.e-6,rtol=0.))
        m.pose(pose,O[0],names);hits=m.collisions();is_hand=lambda b:'_hand_' in b or b.endswith('_wrist_yaw_link')
        hand_depth=max([0.]+[h['depth_m'] for h in hits if h['category']=='object_robot' and any(is_hand(b) for b in h['bodies'])])
        self_depth=max([0.]+[h['depth_m'] for h in hits if h['category']=='robot_robot' and all(is_hand(b) for b in h['bodies'])])
        observed=(identity and a.projection_checkpoint is None and case['retained_fraction']>=.95 and case['required_hand_contact_fraction']>=.98 and case['hand_geometry_screen_passed'] and hand_depth<=.001 and self_depth<=1e-6)
        contact_reference=None
        if observed:
            from .native_hand_bounds import planning_bounds
            limits=planning_bounds(m,names[29:]);assert (command>=limits[:,0]-1e-6).all() and (command<=limits[:,1]+1e-6).all()
            contact_reference=dict(method='Retain the measured loaded physical fingers and absolute native motor commands for identical geometry; numerical load contact is reported, not unfolded into another grasp',maximum_nominal_load_contact_m=.001,observed_selected_pose_contact_m=hand_depth,source_native_report=str(report_file.resolve()),source_native_report_sha256=digest(report_file),source_native_state=str(file.resolve()),source_native_state_sha256=digest(file),source_frame=int(i),source_static_only=not acquired,final_native_hand_limit_m=.003,qualification_inherited=False)
            gaps={s:{d:m.gaps(m.hands[s][d])['gap_m'] for d in ['thumb','index','middle','palm']} for s in digits}
            patch_refit=dict(implementation_sha256=digest(Path(__file__)),measured_loaded_contact_reference=contact_reference,maximum_joint_change_rad=0.,object_digit_gaps_m=gaps,retained_attributed_contact_digits=digits,source_attributed_contact_digits=digits,physical_fingers_bitwise_preserved=True,absolute_native_motor_commands_preserved=True,qualified=False)
        else:
            pose,command,patch_refit=refit_contact_patches(m,pose,O[0],names,guides,digits,data['finger_target']-q[36:],preserve_native_commands=identity,absolute_native_command=data['finger_target'],diagnostic_output=a.output,projection_checkpoint=a.projection_checkpoint)
        patch_refit['source_guides']=guides;patch_refit['guide_audit']=guide_audit
        state=a.output/(name+'.npz');np.savez(state,qpos=pose[None],object_pose_wxyz=O[:1],finger_target=command,joint_names=np.array(names))
        doc=dict(schema='geometric_grip_initialization_v1',clip=name,qualified=False,state_file=str(state.resolve()),state_sha256=digest(state),required_contact_digits=patch_refit['retained_attributed_contact_digits'],source_attributed_contact_digits=digits,
            source_native_report=str(report_file.resolve()),source_native_report_sha256=digest(report_file),source_native_state=str(file.resolve()),source_native_state_sha256=digest(file),source_frame=int(i),source_time_s=float(data['time'][i]),
            selection_score=score,source_retention_fraction=case['retained_fraction'],geometry_scale_transfer=dict(object_axis_size_ratio=scale.tolist(),hand_displacement_world_m={s:v.tolist() for s,v in deltas.items()},arm_ik=ik,fingers_preserved=bool(np.array_equal(pose[36:],q[36:])),contact_patch_refit=patch_refit),scope='Observed unsupported pose only, not an equilibrium/retention certificate. Object-geometry-center and contact-size transfer; new body fitting and ordinary full-motion native qualification required.')
        if contact_reference:doc['measured_loaded_contact_reference']=contact_reference
        if acquired:doc['native_acquisition_record']=dict(path=str(file.resolve()),sha256=digest(file),source_report=str(report_file.resolve()),source_report_sha256=digest(report_file),source_case_data=case['data'],native_full_hand_path_passed=True,physical_initialization_open=True,absolute_motor_source='finger_target_applied[-1]',isolated_only=True,task_body_and_root_not_transferable=True,full_scene_pickup_required=True)
        out=a.output/(name+'.json');out.write_text(json.dumps(doc,indent=2));read(out,names,name);results.append(doc)
    template_bundle=None
    source_bundle=json.loads(assets.read_text())
    if Path(source_bundle['reference_dir']).resolve()==a.references.resolve() and source_bundle.get('grasp_search_geometry',{}).get('template_root'):
        import copy
        root=a.output/'templates';root.mkdir();oldroot=Path(source_bundle['grasp_search_geometry']['template_root'])
        for target in manifest['clips']:
            folder=root/target['clip'];folder.mkdir();oldfile=oldroot/target['clip']/'templates.json'
            if target['clip'] not in a.target_clips:
                (folder/'templates.json').symlink_to(oldfile.resolve());continue
            packet,_,pose,object_pose,physical,motor=read(a.output/(target['clip']+'.json'),names,target['clip'])
            m=RegisteredModel(a.references,target);m.pose(pose,object_pose,names,collisions=False);frames={}
            for side in target['active_hands']:
                body=m.m.body(side+'_wrist_yaw_link').id;frames[side]=dict(position=(m.R@m.d.xpos[body]+m.t).tolist(),rotation=(m.R@m.d.xmat[body].reshape(3,3)).tolist())
            pool=json.loads(oldfile.read_text());assert pool['source_sha256']==target['reference_sha256']
            proposal=dict(index=1,wrist_frames=frames,reference_fingers=physical.tolist(),motor_reference=motor.tolist(),
                loaded_contact_hypothesis=dict(method='Observed unsupported native pose proposed as a new initialization; no retention certificate inherited',source_initialization=str(a.output/(target['clip']+'.json')),source_initialization_sha256=digest(a.output/(target['clip']+'.json')),native_validated=False))
            pool['templates']=[copy.deepcopy(pool['templates'][0]),proposal]
            bias=motor-physical;measured=np.linalg.norm(data['object_hand_contact_force'][max(0,i-5):min(len(force),i+6)],axis=-1).mean(0)
            for multiplier in [.5,1.,2.,4.,8.,16.]:
                cap=float(target['mass_kg'])*9.81*multiplier;reduced=motor.copy();scales={}
                for side,participating in digits.items():
                    for digit in participating:
                        ids=[j for j,n in enumerate(parts) if (n==side+'_wrist_yaw_link' if digit=='palm' else n.startswith(side+'_hand_'+digit+'_'))]
                        load=float(measured[ids].sum());fraction=min(1.,cap/max(load,1.e-9));cols=[j for j,n in enumerate(names[29:]) if n.startswith(side+'_hand_'+digit+'_')]
                        reduced[cols]=physical[cols]+fraction*bias[cols];scales[side+'_'+digit]=dict(source_mean_normal_force_N=load,preload_fraction=fraction)
                variant=copy.deepcopy(proposal);variant.update(index=len(pool['templates']),motor_reference=reduced.tolist())
                variant['loaded_contact_hypothesis']['force_cap_proposal']=dict(per_digit_normal_force_cap_N=cap,weight_multiplier=multiplier,scales=scales,scope='Scale measured motor-minus-pose preload on overpressured digits only; this is an offline proposal, not force control or a friction guarantee')
                pool['templates'].append(variant)
            (folder/'templates.json').write_text(json.dumps(pool,indent=2))
        source_bundle['grasp_search_geometry']['template_root']=str(root.resolve())
        for key in ['grasp_search_robustness','grasp_transport_load','grasp_exact_profiles','grasp_validate_templates_only','grasp_validate_incumbent_only']:source_bundle.pop(key,None)
        source_bundle['grasp_proposal_validation_only']=True
        source_bundle['grasp_exact_profiles']={c['clip']:[([0.]*12+[float(i)]) if c['clip'] in a.target_clips else [0.]*13 for i in range(8)] for c in manifest['clips']}
        template_bundle=a.output/'bundle.json';template_bundle.write_text(json.dumps(source_bundle,indent=2))
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,source_pass_inherited=False,proposals=results,template_bundle=str(template_bundle) if template_bundle else None),indent=2))
    print('OBSERVED_GRIP_INITIALIZATIONS',data['time'][i],score,digits,flush=True)


if __name__=='__main__':main()
