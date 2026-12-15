"""Check bounded root-pose smoothing for full-clip planted feet.

Intermediate motion candidate only; no arm/grasp or dynamics claim.
Targets come from an independently checked foot-support pose. Every frame is
solved. Root smoothing has no task phases and is bounded in displacement and angle.
"""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','projection_report','registration','support_report','support_motion_receipt','destination'):p.add_argument(name,type=Path)
    a=p.parse_args();paths=[a.source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz')]
    paths += [a.projection_report,a.registration,a.support_report,a.support_motion_receipt,Path(__file__)]
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    evidence=json.loads(a.projection_report.read_text())
    for f in paths[:3]:assert evidence['input_sha256'][str(f.resolve())]==hashes[str(f.resolve())]
    registration=json.loads(a.registration.read_text())
    registered_hashes={str(Path(k).resolve()):v for k,v in registration['input_sha256'].items()}
    for f in paths[:3]:assert registered_hashes[str(f.resolve())]==hashes[str(f.resolve())]
    up=np.asarray(registration['rigid_transform']['rotation']).T@np.array([0.,0.,1.])
    targets=np.asarray(evidence['fixed_foot_targets_m']);foot_rotations=np.asarray(evidence['fixed_foot_rotations'])
    support=json.loads(a.support_report.read_text()); anchor=json.loads(a.support_motion_receipt.read_text())
    assert support['complete'] and len(support['support_distance_controls'])==15
    assert support['foot_support']['note'].startswith('Certified nonnegative convex gap')
    assert np.allclose(anchor['fixed_foot_targets_m'],targets,atol=1e-12,rtol=0)
    assert np.allclose(anchor['fixed_foot_rotations'],foot_rotations,atol=1e-12,rtol=0)
    support_motion=a.support_motion_receipt.parent/'g1_motion.npz'
    assert hashlib.sha256(support_motion.read_bytes()).hexdigest()==anchor['output_motion_sha256']
    assert support['input_sha256'][str(support_motion.resolve())]==anchor['output_motion_sha256']
    for f in (paths[0],paths[2]):assert support['input_sha256'][str(f.resolve())]==hashes[str(f.resolve())]
    hashes[str(support_motion.resolve())]=anchor['output_motion_sha256']
    shifts=[]
    for index,side in enumerate(('left','right')):
        shift=.0001-support['foot_support']['summary'][side]['maximum_gap_m']
        assert abs(shift)<.01
        targets[index]+=up*shift;shifts.append(float(shift))
    m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m);original=np.load(paths[1])['qpos']
    rotations=Rotation.from_quat(original[:,[4,5,6,3]])
    reference_rotation=rotations[0]
    relative=(reference_rotation.inv()*rotations).as_rotvec()
    assert np.linalg.norm(relative,axis=1).max()<np.pi-.1
    trials=[]
    difference=np.diff(np.eye(len(original)),n=2,axis=0)
    for smoothing,displacement,rotation_weight in ((10.,-.005,1.),(10.,-.008,1.),(10.,-.012,1.)):
        smooth=np.linalg.solve(np.eye(len(original))+smoothing*difference.T@difference,original[:,:3])
        trial=original.copy();trial[:,:3]=smooth+up*displacement
        smooth_relative=np.linalg.solve(np.eye(len(original))+rotation_weight*difference.T@difference,relative)
        smooth_rotations=reference_rotation*Rotation.from_rotvec(smooth_relative)
        rotation_changes=np.degrees((smooth_rotations*rotations.inv()).magnitude())
        if rotation_changes.max()>3.:
            trials.append(dict(translation_smoothing_weight=smoothing,rotation_smoothing_weight=rotation_weight,rejected='Angular correction exceeds 3 degree bound',max_rotation_change_deg=float(rotation_changes.max())))
            continue
        trial[:,3:7]=smooth_rotations.as_quat()[:,[3,0,1,2]]
        root_delta=trial[:,:3]-original[:,:3]
        if np.linalg.norm(root_delta,axis=1).max()>.03:raise ValueError('Root correction exceeds 3 cm diagnostic bound')
        changed=[];errors=[]
        for index,side in enumerate(('left','right')):
            joints=[j for j in range(m.njnt) if m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE
                    and m.joint(j).name.startswith(tuple(side+'_'+part for part in ('hip_','knee_','ankle_')))]
            adr=m.jnt_qposadr[joints];changed.extend(map(int,adr));foot=m.body(side+'_ankle_roll_link').id
            previous=original[0,adr].copy()
            for frame in range(len(trial)):
                def residual(x):
                    d.qpos[:]=trial[frame];d.qpos[adr]=x;mujoco.mj_kinematics(m,d)
                    return np.r_[(d.xpos[foot]-targets[index])*1000,
                                 Rotation.from_matrix(d.xmat[foot].reshape(3,3)@foot_rotations[index].T).as_rotvec()*100]
                solutions=[]
                for seed in (previous,original[frame,adr]):
                    fit=least_squares(residual,np.clip(seed,m.jnt_range[joints,0]+1e-8,m.jnt_range[joints,1]-1e-8),
                                      bounds=(m.jnt_range[joints,0],m.jnt_range[joints,1]),max_nfev=150,
                                      ftol=1e-12,xtol=1e-12,gtol=1e-12)
                    error=residual(fit.x);solutions.append((float(error@error),fit.x.copy(),error.copy()))
                _,x,error=min(solutions,key=lambda row:row[0]);trial[frame,adr]=x;previous=x.copy()
                errors.append(dict(frame=frame,side=side,position_error_m=float(np.linalg.norm(error[:3])/1000),
                                   rotation_error_rad=float(np.linalg.norm(error[3:])/100)))
        steps=np.degrees(abs(np.diff(trial[:,changed],axis=0)))
        worst=np.unravel_index(np.argmax(steps),steps.shape)
        row=dict(rotation_smoothing_weight=rotation_weight,max_rotation_change_deg=float(rotation_changes.max()),rms_rotation_change_deg=float(np.sqrt(np.mean(rotation_changes**2))),translation_smoothing_weight=smoothing,max_root_change_m=float(np.linalg.norm(root_delta,axis=1).max()),rms_root_change_m=float(np.sqrt(np.mean(np.sum(root_delta**2,axis=1)))),max_root_step_m=float(np.linalg.norm(np.diff(trial[:,:3],axis=0),axis=1).max()),root_orientation_unchanged=False,constant_root_height_delta_m=displacement,root_translation_delta_m=(up*displacement).tolist(),
                 failed_pose_checks=sum(x['position_error_m']>1e-6 or x['rotation_error_rad']>1e-5 for x in errors),
                 max_position_error_m=max(x['position_error_m'] for x in errors),
                 max_rotation_error_rad=max(x['rotation_error_rad'] for x in errors),
                 max_leg_step_deg=float(steps[worst]),worst_step_frames=[int(worst[0]),int(worst[0]+1)],
                 worst_step_qpos_address=changed[worst[1]],frames=len(trial))
        trials.append(row);print(json.dumps(row),flush=True)
        if not row['failed_pose_checks'] and row['max_leg_step_deg']<=3.1:break
    for f,h in hashes.items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    a.destination.mkdir(parents=True,exist_ok=False)
    report=dict(complete=True,candidate_only=True,accepted=False,motion_written=False,input_sha256=hashes,trials=trials,
                limitations=['Leg kinematics only; bounded root-pose changes also displace the upper body.',
                             'Arm/grasp feasibility, collisions, source semantics and dynamics require separate checks.',
                             'Failure of these seeds is not a proof of global infeasibility.'])
    assert len(trials)>=1
    row=trials[-1]
    if row.get('rejected') or row['failed_pose_checks'] or row['max_leg_step_deg']>3.1:
        (a.destination/'failure.json').write_text(json.dumps(report,indent=2))
        raise ValueError('Support/continuity gate failed; no motion saved')
    unchanged=np.ones(m.nq,bool);unchanged[:7]=False;unchanged[changed]=False
    assert np.array_equal(trial[:,unchanged],original[:,unchanged])
    for item in a.source.iterdir():
        if item.name in ('scene.xml','object_motion.npz','human_parameters.npz','scene_parameters.json','retarget_receipt.json','hand_model.json','environment','bottle_parameters.json'):
            (a.destination/item.name).symlink_to(item.resolve(),target_is_directory=item.is_dir())
    values=dict(np.load(paths[1]));values.update(qpos=trial,root_translation=trial[:,:3],root_quaternion_wxyz=trial[:,3:7],joint_positions=trial[:,7:]);values.pop('body_positions',None)
    np.savez(a.destination/'g1_motion.npz',**values)
    report.update(motion_written=True,source=str(a.source.resolve()),upper_body_joint_values_unchanged=True,object_scene_unchanged=True,
                  fixed_foot_targets_m=targets.tolist(),fixed_foot_rotations=foot_rotations.tolist(),certified_support_target_shift_m=shifts,
                  output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
                  pending=['Full source/registered-room subframe collisions','Full parent/candidate video and source semantics','Grasp support','Continuous foot support; framewise IK alone is insufficient'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
