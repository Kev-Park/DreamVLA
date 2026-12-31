"""Screen signed gravity-compensation commands for geometric hook hypotheses.

Preserve an unchanged measured-grasp control. Reuse existing hook wrist/physical
poses, replacing uniform closing preload with contact-Jacobian motor offsets.
The data are isolated load-screen proposals, not acquired or full-task grasps.
Native gains, effort/target limits, geometry, masses and policy interface stay
fixed. No static result may qualify a training reference.
"""
import argparse,copy,json,subprocess
from pathlib import Path
import numpy as np
import mujoco as mj
from .reference_diagnostics import RegisteredModel,digest
from .repair_reference_support import restore_wrists
from .native_hand_bounds import planning_bounds
from .native_grasp_geometry import GeometryPlanner


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['assets','calibration_report','output']:p.add_argument('--'+k.replace('_','-'),dest=k,type=Path,required=True)
    p.add_argument('--clips',nargs='+',required=True);a=p.parse_args()
    b=json.loads(a.assets.read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text())
    calibration=json.loads(a.calibration_report.read_text());assert calibration['complete'] and calibration['articulation_kinematics_flushed_before_step']
    props=calibration['finger_dof_properties'];kp=np.array(props['joint_stiffness']);effort=np.array(props['joint_effort_limits'])
    np.testing.assert_allclose(kp,np.tile(kp[0],(len(kp),1)));kp=kp[0];effort=effort[0];assert (kp>0).all() and (effort>0).all()
    oldroot=Path(b['grasp_search_geometry']['template_root']);a.output.mkdir(parents=True,exist_ok=False);root=a.output/'templates';root.mkdir();records=[]
    for c in manifest['clips']:
        d=root/c['clip'];d.mkdir();file=oldroot/c['clip']/'templates.json'
        if c['clip'] not in a.clips:(d/'templates.json').symlink_to(file.resolve());continue
        pool=json.loads(file.read_text());assert pool['source_sha256']==c['reference_sha256'] and len(pool['templates'])>=2
        seed=copy.deepcopy(pool['templates'][1]);source_checks=seed['loaded_contact_hypothesis']['fitted_contacts']
        model=RegisteredModel(refs,c);t,Q,O,names=model.load();assert names==calibration['joint_names']
        # Finite differences of float32 native snapshots at 1e-6 radians have
        # quantized step sizes. Solve/check geometry in float64; physics and
        # the measured source data retain their original precision.
        frame=int(pool['frame']);q=Q[frame].astype(np.float64);obj=O[frame].astype(np.float64);q[36:]=np.array(seed['reference_fingers'])
        goals={s:[(model.R.T@(np.array(v['position'])-model.t),model.R.T@np.array(v['rotation']))] for s,v in seed['wrist_frames'].items()}
        q=restore_wrists(model,q[None],obj[None],names,goals)[0];model.pose(q,obj,names,collisions=False)
        errors=[]
        for s,v in seed['wrist_frames'].items():
            body=model.m.body(s+'_wrist_yaw_link').id
            from scipy.spatial.transform import Rotation
            errors.append(dict(side=s,position_m=float(np.linalg.norm(model.R@model.d.xpos[body]+model.t-v['position'])),angle_rad=float(Rotation.from_matrix(np.array(v['rotation']).T@model.R@model.d.xmat[body].reshape(3,3)).magnitude())))
        if not all(v['position_m']<.0001 and v['angle_rad']<.001 for v in errors):
            q,isolated=GeometryPlanner.fit_isolated_pose(model,q,obj,names,{s:(np.array(v['position']),np.array(v['rotation'])) for s,v in seed['wrist_frames'].items()})
            errors=[dict(side=v['side'],position_m=v['position_m'],angle_rad=v['orientation_rad']) for v in isolated]
        assert all(v['position_m']<.0001 and v['angle_rad']<.001 for v in errors),errors
        base=np.array(seed['reference_fingers']);incumbent=np.array(pool['templates'][0]['motor_reference']);torque=np.zeros(14);valid_sides=[];contacts=[]
        for check in source_checks:
            side=check['side'];cols=np.array([j for j,n in enumerate(names[29:]) if n.startswith(side+'_')])
            if not check['valid']:
                base[cols]=incumbent[cols];continue
            valid_sides.append(side);component=model.m.geom(check['load_bearing_face_revision']['selected_component']).id
            model.pose(q,obj,names,collisions=False);options=[]
            for g in model.hands[side]['middle']:
                witness=np.zeros(6);gap=mj.mj_geomDistance(model.m,model.d,int(g),component,1.,witness);options.append((float(gap),int(g),witness.copy()))
            gap,g,w=min(options,key=lambda v:v[0]);assert abs(gap)>.000000001
            normal=model.R@((w[3:]-w[:3])/gap);assert normal[2]>.5,(side,normal)
            cols=np.array([j for j,n in enumerate(names[29:]) if n.startswith(side+'_hand_middle_')]);dofs=np.array([model.m.jnt_dofadr[model.m.joint(names[29+j]).id] for j in cols])
            P,A=np.zeros((2,3,model.m.nv));body=int(model.m.geom_bodyid[g]);mj.mj_jac(model.m,model.d,P,A,w[:3],body)
            force=np.array([0.,0.,float(c['mass_kg'])*9.81/len(c['active_hands'])]);tau=(model.R@P[:,dofs]).T@force
            point=model.d.xmat[body].reshape(3,3).T@(w[:3]-model.d.xpos[body]);finite=[];step=1e-6
            for j in cols:
                values=[]
                for sign in [1,-1]:
                    probe=q.copy();probe[36+j]+=sign*step;model.pose(probe,obj,names,collisions=False)
                    world=model.R@(model.d.xpos[body]+model.d.xmat[body].reshape(3,3)@point)+model.t;values.append(float(world@force))
                finite.append((values[0]-values[1])/(2*step))
            error=float(abs(np.array(finite)-tau).max());assert error<1e-5,(tau,finite)
            torque[cols]=tau
            contacts.append(dict(side=side,contact_geom=model.m.geom(g).name,object_component=model.m.geom(component).name,gap_m=gap,normal_world=normal.tolist(),force_on_object_world_N=force.tolist(),joint_names=[names[29+j] for j in cols],gravity_motor_torque_Nm=tau.tolist(),virtual_work_finite_difference_error_Nm=error))
        assert valid_sides
        limits=planning_bounds(model,names[29:]);new=[copy.deepcopy(pool['templates'][0])]
        for scale in [0.,.5,.75,1.,1.25,1.5,2.]:
            requested=base+np.clip(scale*torque,-effort,effort)/kp;command=np.clip(requested,limits[:,0],limits[:,1])
            v=copy.deepcopy(seed);v.pop('measured_native_incumbent',None);v.update(index=len(new),motor_reference=command.tolist(),loaded_contact_hypothesis=dict(method=__doc__,source_template_sha256=digest(file),source_template_index=1,source_geometry_checks=source_checks,gravity_scale=scale,signed_gravity_contacts=contacts,unchanged_incumbent_hand_sides=[s for s in c['active_hands'] if s not in valid_sides],maximum_command_clamp_rad=float(abs(command-requested).max()),native_validated=False));new.append(v)
        pool['templates']=new;(d/'templates.json').write_text(json.dumps(pool,indent=2));records.append(dict(clip=c['clip'],contacts=contacts,wrist_IK=errors,valid_hook_sides=valid_sides,source_template_sha256=digest(file)))
        print('HOOK_GRAVITY_BANK',c['clip'],contacts,flush=True)
    b['grasp_search_geometry']['template_root']=str(root.resolve())
    for key in ['grasp_motor_reference_search','grasp_validate_templates_only','grasp_validate_incumbent_only','grasp_search_robustness','grasp_transport_load']:b.pop(key,None)
    b['grasp_proposal_validation_only']=True
    b['grasp_exact_profiles']={c['clip']:[[0.]*12+[float(i if c['clip'] in a.clips else 0)] for i in range(8)] for c in manifest['clips']}
    (a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,source_assets_sha256=digest(a.assets),calibration_report_sha256=digest(a.calibration_report),records=records,generator_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()),indent=2))


if __name__=='__main__':main()
