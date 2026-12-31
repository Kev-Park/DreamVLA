"""Retain an observed safe acquisition without changing its approach.

At an exact source frame, preserve the source wrists, then smoothly acquire the
observed physical wrist/object relation. Transport both wrists through one
shared rigid object frame and retain the existing finger motor-reference
posture. The independent object path is not snapped to a displaced measurement.
Blend to the source withdrawal over its opening interval.
Arm IK is attempted first; a measured reach failure permits strongly
regularized waist IK. Root, feet, legs and clock stay fixed. The object stays
fixed unless a separately attributed clearance proposal is provided. Native
safe-anchor evidence is not a complete pickup certificate.
"""
import argparse, copy, json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel, digest
from .stance_lock import audit


def smooth(u):
    u=np.clip(u,0.,1.);return u*u*u*(10+u*(-15+6*u))


def held_finger_channels(clock,physical,motor,measured,active,anchor,opening,departure,minimum_transition_s=0.):
    """Keep compensated drives separate from measured physical grip targets."""
    desired=physical.copy();commands=motor.copy()
    duration=max(.2,minimum_transition_s,1.875*float(abs(measured[active]-physical[anchor,active]).max())/2.5)
    for i in range(anchor+1,departure+1):
        load=smooth((clock[i]-clock[anchor])/duration)
        release=smooth((clock[i]-clock[opening])/max(clock[departure]-clock[opening],1e-9))
        held=(1-load)*physical[anchor,active]+load*measured[active]
        if i<opening:
            desired[i,active]=held
        else:
            # The source is already an opening waveform. Transfer only the
            # held-grasp offset; blending toward its instantaneous value again
            # would square opening progress and delay release.
            desired[i,active]=physical[i,active]+(1-release)*(held-physical[opening,active])
            # Retaining a physical grip is not permission to flatten a tested
            # drive waveform. It can encode deliberate, timed preload relief.
            # Opening synthesis, if needed, is a separate attributed stage.
    return desired,commands,duration


def blend_grasp_relation(initial,observed,progress):
    """Blend local rigid frames; never blend or rewrite the world object path."""
    p=(1-progress)*np.asarray(initial['position_object'])+progress*np.asarray(observed['position_object'])
    A=np.asarray(initial['rotation_object']);B=np.asarray(observed['rotation_object'])
    C=Rotation.from_rotvec(progress*Rotation.from_matrix(B@A.T).as_rotvec()).as_matrix()@A
    return dict(position_object=p,rotation_object=C)


def source_release_relation(position,rotation,opening_position,opening_rotation,held,progress):
    """Retain the source release residual once in the object's local frame."""
    p=position+(1-progress)*(np.asarray(held['position_object'])-opening_position)
    correction=np.asarray(held['rotation_object'])@opening_rotation.T
    B=Rotation.from_rotvec((1-progress)*Rotation.from_matrix(correction).as_rotvec()).as_matrix()@rotation
    return p,B


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ['probe','output']:p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True)
    p.add_argument('--anchor-time',type=float,required=True)
    p.add_argument('--object-path-proposal',type=Path,help='Independent bounded clearance proposal, preserving the acquired prefix and final object pose')
    a=p.parse_args();raw=json.loads((a.probe/'report.json').read_text());assert raw['complete']
    case,=[c for c in raw['cases'] if c['clip']==a.clip and c['data']==a.case_data]
    file=a.probe/a.case_data;assert digest(file)==case['data_sha256']
    profile=case['profile'];assert profile.get('playback_rate',1.)==1. and not profile.get('diagnostic_preload_scale',0.) and profile['parameters'][6:]==[0.,0.]
    asset_file=Path(raw['assets_path']);assert digest(asset_file)==raw['assets_sha256']
    bundle=json.loads(asset_file.read_text());refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text())
    clip,=[c for c in manifest['clips'] if c['clip']==a.clip];assert clip['reference_sha256']==case['reference_sha256']
    model=RegisteredModel(refs,clip);clock,Q,O,names=model.load();anchor=int(np.argmin(abs(clock-a.anchor_time)));assert abs(clock[anchor]-a.anchor_time)<1e-7
    original_objects=O.copy();object_path_evidence=None
    if a.object_path_proposal:
        object_path_evidence=json.loads((a.object_path_proposal/'report.json').read_text())
        path=a.object_path_proposal/'object_path.npz'
        assert object_path_evidence['complete'] and object_path_evidence['clip']==a.clip
        assert object_path_evidence['source_reference_sha256']==clip['reference_sha256']
        assert object_path_evidence['source_native_sha256']==case['data_sha256']
        assert digest(path)==object_path_evidence['object_path_sha256']
        assert object_path_evidence['after']['maximum_clearance_violation_m']<2e-5
        with np.load(path) as z:
            np.testing.assert_array_equal(clock,z['time']);np.testing.assert_array_equal(original_objects,z['original_object_pose_wxyz']);O=z['object_pose_wxyz'].copy()
        np.testing.assert_array_equal(O[:anchor+1],original_objects[:anchor+1]);np.testing.assert_array_equal(O[-1],original_objects[-1]);np.testing.assert_array_equal(O[:,3:],original_objects[:,3:])
    with np.load(refs/clip['reference']) as z:source_motor=z['finger_joint_positions'].copy()
    with np.load(file) as z:
        k=int(np.argmin(abs(z['time']-a.anchor_time)));assert abs(z['time'][k]-a.anchor_time)<1e-6
        actual=z['qpos'][k].copy();actual_obj=z['object_pose_wxyz'][k].copy()
        # The probe writes body states before each PhysX step; its recorded
        # state is after contact impulses, so small body deflections are real.
        # Reference identity and joint order establish attribution, not an
        # incorrect assertion that the post-step body equals its command.
        np.testing.assert_array_equal(z['joint_names'],names)
        body_deflection=dict(root_translation_m=float(np.linalg.norm(actual[:3]-Q[anchor,:3])),maximum_body_joint_rad=float(abs(actual[7:36]-Q[anchor,7:36]).max()))
        force=np.linalg.norm(z['object_robot_force'][k],axis=-1)
        contact={s:float(force[[j for j,b in enumerate(raw['robot_contact_filter_bodies']) if b.startswith(s+'_hand_')]].sum()) for s in clip['active_hands']}
        assert all(v>.1 for v in contact.values())
        supported=bool(z['object_environment_contact_force'][k,2]>.1*clip['mass_kg']*9.81)
        hand_columns=np.array([any(n.startswith(s+'_hand_') or n in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in clip['active_hands']) for n in raw['robot_contact_filter_bodies']])
        native_depth=np.maximum(0.,-z['native_contact_min_separation'][k])
        native_hand_depth=float(native_depth[hand_columns].max(initial=0.))
        assert native_hand_depth<=.003,'The retained acquisition anchor must also pass the unchanged SDK contact limit'
    model.pose(actual,actual_obj,names)
    depth=max([0.]+[h['depth_m'] for h in model.collisions() if h['category']=='object_robot' and any('_hand_' in b or 'wrist' in b for b in h['bodies'])]);assert depth<=.003,'Choose a genuinely clear native contact frame'
    opening,depart=clip.get('contact_release_evidence',{}).get('finger_opening_interval_frames',[len(Q)-1,len(Q)-1])
    assert anchor<opening<=depart<len(Q)
    active=np.array([j for j,n in enumerate(names[29:]) if any(n.startswith(s+'_') for s in clip['active_hands'])])
    axes=Rotation.from_quat(O[:,[4,5,6,3]]).as_matrix()
    def relations(pose,object_pose):
        model.pose(pose,object_pose,names,collisions=False);A=Rotation.from_quat(object_pose[[4,5,6,3]]).as_matrix();out={}
        for side in clip['active_hands']:
            body=model.m.body(side+'_wrist_yaw_link').id
            position=model.R@model.d.xpos[body]+model.t;basis=model.R@model.d.xmat[body].reshape(3,3)
            out[side]=dict(position_object=(A.T@(position-object_pose[:3])).tolist(),rotation_object=(A.T@basis).tolist())
        return out
    initial_relative=relations(Q[anchor],O[anchor]);relative=relations(actual,actual_obj)
    relation_position_change=max(np.linalg.norm(np.array(relative[s]['position_object'])-initial_relative[s]['position_object']) for s in relative)
    relation_angle_change=max(Rotation.from_matrix(np.array(relative[s]['rotation_object'])@np.array(initial_relative[s]['rotation_object']).T).magnitude() for s in relative)
    relation_transition=max(.2,1.875*relation_position_change/.1,1.875*relation_angle_change/.6)
    physical,motor,physical_transition=held_finger_channels(clock,Q[:,36:],source_motor,actual[36:],active,anchor,opening,depart,relation_transition)
    assert physical_transition<clock[opening]-clock[anchor],'Insufficient carry time for a continuous observed-grasp transition'
    model.pose(Q[opening],original_objects[opening],names,collisions=False)
    opening_axes=Rotation.from_quat(original_objects[opening,[4,5,6,3]]).as_matrix()
    opening_relations={}
    for side in relative:
        b=model.m.body(side+'_wrist_yaw_link').id
        opening_relations[side]=(opening_axes.T@(model.R@model.d.xpos[b]+model.t-original_objects[opening,:3]),opening_axes.T@model.R@model.d.xmat[b].reshape(3,3))
    def solve_chain(free_waist=False):
        columns=np.array([7+j for j,n in enumerate(names) if (any(n.startswith(s+'_') for s in relative) and any(x in n for x in ['shoulder','elbow','wrist'])) or (free_waist and n.startswith('waist_'))])
        joints=np.array([model.m.joint(names[j-7]).id for j in columns]);dofs=model.m.jnt_dofadr[joints];bounds=model.m.jnt_range[joints]
        result=Q.copy();maximum_position=maximum_angle=0.
        weights=np.array([2. if names[j-7].startswith('waist_') else .02 for j in columns]);velocity=np.array([2. if names[j-7].startswith('waist_') else 7.2 for j in columns])
        for i in range(anchor+1,depart+1):
            release=smooth((clock[i]-clock[opening])/max(clock[depart]-clock[opening],1e-9)) if i>=opening else 0.
            model.pose(Q[i],O[i],names,collisions=False);goals={}
            for side,r in relative.items():
                r=blend_grasp_relation(initial_relative[side],r,smooth((clock[i]-clock[anchor])/physical_transition))
                body=model.m.body(side+'_wrist_yaw_link').id;original=model.R@model.d.xpos[body]+model.t;B=model.R@model.d.xmat[body].reshape(3,3)
                carried=O[i,:3]+axes[i]@np.array(r['position_object']);carried_B=axes[i]@np.array(r['rotation_object'])
                if i<opening:position,rotation=carried,carried_B
                else:
                    local=axes[i].T@(original-original_objects[i,:3]);local_B=axes[i].T@B
                    p,B=source_release_relation(local,local_B,*opening_relations[side],r,release)
                    position,rotation=O[i,:3]+axes[i]@p,axes[i]@B
                goals[body]=(model.R.T@(position-model.t),model.R.T@rotation)
            def value(v,jacobian=False):
                pose=Q[i].copy();pose[columns]=v;model.pose(pose,O[i],names,collisions=False);rows=[]
                for body,(position,rotation) in goals.items():
                    if jacobian:
                        J=np.zeros((3,model.m.nv));A=J.copy();mj.mj_jacBody(model.m,model.d,J,A,body);rows.extend([1000*J[:,dofs],-100*A[:,dofs]])
                    else:rows.extend([1000*(model.d.xpos[body]-position),100*Rotation.from_matrix(rotation@model.d.xmat[body].reshape(3,3).T).as_rotvec()])
                rows.append(np.diag(weights) if jacobian else weights*(v-Q[i,columns]))
                return np.vstack(rows) if jacobian else np.concatenate(rows)
            lo=np.maximum(bounds[:,0]+1e-8,result[i-1,columns]-velocity/30);hi=np.minimum(bounds[:,1]-1e-8,result[i-1,columns]+velocity/30);assert np.all(lo<hi)
            fit=least_squares(value,np.clip(Q[i,columns],lo+1e-9,hi-1e-9),jac=lambda v:value(v,True),bounds=(lo,hi),max_nfev=100,ftol=1e-11,xtol=1e-11,gtol=1e-11)
            result[i,columns]=fit.x;value(fit.x)
            for body,(position,rotation) in goals.items():
                maximum_position=max(maximum_position,float(np.linalg.norm(model.d.xpos[body]-position)));maximum_angle=max(maximum_angle,float(Rotation.from_matrix(rotation@model.d.xmat[body].reshape(3,3).T).magnitude()))
            result[i,36:]=physical[i]
        return result,maximum_position,maximum_angle,columns
    result,maximum_position,maximum_angle,columns=solve_chain()
    arm_only_error=maximum_position;waist_escalation=False
    if maximum_position>.001:
        improved,position_error,angle_error,expanded_columns=solve_chain(True)
        if position_error<maximum_position:
            result,maximum_position,maximum_angle,columns=improved,position_error,angle_error,expanded_columns;waist_escalation=True
    untouched=np.array([j for j in range(36) if j not in columns]);np.testing.assert_array_equal(result[:,untouched],Q[:,untouched]);np.testing.assert_array_equal(result[:anchor+1],Q[:anchor+1]);np.testing.assert_array_equal(result[depart+1:],Q[depart+1:])
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir();new=copy.deepcopy(manifest);paired=dict(complete=True,cases=[],policy_evaluated=False);metrics={}
    for label,values in [('parent',Q),('candidate',result)]:
        objects=original_objects if label=='parent' else O
        metrics[label]=audit(model,clock,values,objects,names,True);f=states/(a.clip+'_'+label+'.npz');np.savez(f,time=clock,qpos=values,object_pose_wxyz=objects,joint_names=np.array(names));paired['cases'].append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=f.name,data_sha256=digest(f),frames=len(clock),duration_s=float(clock[-1]),termination=['Kinematic shared-grasp hypothesis; independent object animation; not pickup'],kinematic_calibration=clip['kinematic_calibration']))
    evidence=dict(source_data=str(file.resolve()),source_data_sha256=digest(file),anchor_time_s=a.anchor_time,anchor_frame=anchor,native_post_step_body_deflection=body_deflection,native_anchor_hand_overlap_m=depth,native_anchor_hand_forces_N=contact,native_anchor_supported=supported,source_wrist_relation_to_reference_object=initial_relative,arm_only_wrist_error_m=arm_only_error,waist_escalation=waist_escalation,maximum_wrist_IK_error_m=maximum_position,maximum_wrist_IK_error_rad=maximum_angle,acquisition_prefix_bitwise_preserved=True,physical_finger_target_transition_s=physical_transition,compensated_motor_targets_held_separately=True,scope=__doc__)
    evidence['native_anchor_sdk_hand_depth_m']=native_hand_depth
    evidence['release_transport_method']='Source opening/withdrawal residual with fading held-grasp offset; no second blending of the source waveform'
    evidence.update(source_reference_wrist_relation=initial_relative,observed_physical_wrist_object_relation=relative,grasp_relation_method='Smoothly transition from the exact source anchor to the observed actual wrist/actual object frame; preserve the independent object trajectory.',maximum_grasp_relation_position_change_m=float(relation_position_change),maximum_grasp_relation_angle_change_rad=float(relation_angle_change),grasp_relation_transition_s=float(physical_transition))
    np.testing.assert_array_equal(motor,source_motor)
    evidence['source_motor_waveform_bitwise_preserved']=True
    evidence['object_path_clearance_proposal']=object_path_evidence
    for c in new['clips']:
        dest=outrefs/c['reference']
        if c['clip']!=a.clip:dest.symlink_to((refs/c['reference']).resolve());continue
        with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
        data.update(body_joint_positions=result[:,7:36],finger_joint_positions=motor,finger_physical_joint_positions=result[:,36:],object_pose_wxyz=O)
        if object_path_evidence:data['object_pose_wxyz_extracted_prior']=original_objects
        np.testing.assert_array_equal(motor[:anchor+1],source_motor[:anchor+1])
        np.savez(dest,**data);c['reference_sha256']=digest(dest);c['retained_native_grasp']=evidence
        c['motion_revision_interval_frames']=[anchor+1,len(Q)-1]
        c['local_repair_dofs']=sorted(set(c.get('local_repair_dofs',[]))|{names[j-7] for j in columns})
        for key in ['native_tracking_clearance','grasp_posture_lock','grasp_motion_targets']:
            if key in c:c.setdefault('superseded_grasp_hypotheses',[]).append(dict(field=key,evidence=c.pop(key)))
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));bundle['reference_dir']=str(outrefs.resolve());(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    for item in paired['cases']:
        attributed_refs=refs if item['label']=='parent' else outrefs
        item.update(reference_dir=str(attributed_refs.resolve()),reference_manifest_sha256=digest(attributed_refs/'manifest.json'))
    (states/'report.json').write_text(json.dumps(paired,indent=2))
    receipt=dict(complete=True,accepted=False,executable=False,training_gate_passed=False,method=__doc__,calibration=clip['kinematic_calibration'],initialization=dict(path=str((states/(a.clip+'_parent.npz')).resolve()),sha256=digest(states/(a.clip+'_parent.npz'))),clips=[dict(clip=a.clip,metrics=metrics)],retained_native_grasp=evidence)
    (a.output/'report.json').write_text(json.dumps(receipt,indent=2));print('RETAINED_ACQUISITION',a.clip,maximum_position,metrics['candidate']['collision_240hz']['maximum_depth_m'],flush=True)


if __name__=='__main__':main()
