"""Fit a full motion using one independently checked placement and contact anchors.

Environment, object path and observed contact targets stay fixed. The constant
placement is an embodiment adaptation, not recovered human translation. Internal
frame checks do not replace dense independent audits or full-video review.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation, Slerp
from demo_box_separation import stable_contacts
from demo_fit_room_proxies import build
from demo_source_landmark_objective import SourceLandmarks
from fit_demo_dreamcontrol_hands import kin, belongs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','prior','alignment','registration','room_glb','contact_targets','placement','anchors','destination'):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    paths=[a.source/name for name in ('scene.xml','g1_motion.npz','object_motion.npz')]
    paths += [a.prior/'g1_motion.npz',a.alignment,a.registration,a.room_glb,a.contact_targets,
              a.placement/'selected_pose.json',a.placement/'selected_pose.npz',a.placement/'room/room_hull_audit.json',
              a.anchors/'reachability.json',a.anchors/'diagnostic_poses.npz',Path(__file__),
              Path(__file__).with_name('demo_box_separation.py'),Path(__file__).with_name('demo_fit_room_proxies.py')]
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    assert hashlib.sha256((a.prior/'object_motion.npz').read_bytes()).hexdigest()==hashes[str(paths[2].resolve())]
    placement=json.loads(paths[8].read_text());support=json.loads(paths[10].read_text());checks=json.loads(paths[11].read_text())
    assert checks['waist_yaw_limit_deg']==20
    tilt_limit_deg=float(checks.get('torso_tilt_limit_deg',10.))
    assert 0<tilt_limit_deg<=12.
    assert placement['complete'] and placement['static_gravity_feasible'] and placement['source_maximum_penetration_m']<=1e-8
    assert support['complete'] and support['single_pose_only'] and support['maximum_proxy_depth_m']<=1e-8
    assert max(v['maximum_gap_m'] for v in support['foot_support']['summary'].values())<=.000101
    for p in paths[:3]:
        assert placement['input_sha256'][str(p.resolve())]==hashes[str(p.resolve())]
        assert checks['input_sha256'][str(p.resolve())]==hashes[str(p.resolve())]
    assert placement['output_pose_sha256']==hashes[str(paths[9].resolve())]
    assert support['input_sha256'][str(paths[9].resolve())]==hashes[str(paths[9].resolve())]
    delta=np.asarray(placement['selected']['root_delta_m']);assert np.linalg.norm(delta)<=.12
    values=dict(np.load(paths[1]));grounded=values['qpos'];original=np.load(paths[3])['qpos'];objects=dict(np.load(paths[2]))
    candidate=grounded.copy();candidate[:,:3]+=delta
    n=len(candidate);fps=float(values['fps']);assert original.shape==candidate.shape and n==len(objects['position'])
    registration=json.loads(a.registration.read_text());room_rotation=np.asarray(registration['rigid_transform']['rotation'])
    assert abs((room_rotation@delta)[2])<1e-8
    anchor_q=np.load(paths[9])['qpos'];anchor_frame=int(np.load(paths[9])['source_frame'])
    assert anchor_frame==n-1 and np.allclose(anchor_q[:7],candidate[-1,:7],atol=1e-9,rtol=0)
    target_info=json.loads(a.contact_targets.read_text())
    contact=np.asarray(target_info['contact_weight'])
    assert contact.shape==(n,) and np.all((contact>=0)&(contact<=1))
    model=mujoco.MjModel.from_xml_path(str(paths[0]))
    a.destination.mkdir(parents=True,exist_ok=False)
    native = model
    mutable_names = [model.geom(g).name for g in range(model.ngeom) if belongs(model, int(model.geom_bodyid[g]), model.body('pelvis').id) and (model.geom_contype[g] or model.geom_conaffinity[g])]
    model, room = build(paths[0], a.room_glb, a.registration, candidate, mutable_names, native_contacts=True)
    model.opt.disableflags = 0; model.opt.ccd_tolerance = 1e-10; model.opt.ccd_iterations = 200
    model.geom_margin[:] = np.maximum(model.geom_margin, .002); model.pair_margin[:] = np.maximum(model.pair_margin, .002)
    data = mujoco.MjData(model)
    arm = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and model.joint(j).name.startswith(('waist_', 'right_shoulder_', 'right_elbow_', 'right_wrist_'))]
    fingers = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and model.joint(j).name.startswith('right_hand_')]
    idle = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and model.joint(j).name.startswith(('left_shoulder_', 'left_elbow_', 'left_wrist_', 'left_hand_'))]
    assert len(arm) == 10 and len(fingers) == 7 and len(idle) == 14
    adr = model.jnt_qposadr[arm]; finger_adr = model.jnt_qposadr[fingers]; idle_adr = model.jnt_qposadr[idle]
    yaw_index=arm.index(model.joint('waist_yaw_joint').id)
    candidate[:, idle_adr] = anchor_q[idle_adr]
    wrist = model.body('right_wrist_yaw_link').id; torso = model.body('torso_link').id; oid = model.body('demo_object').id; mc = model.body_mocapid[oid]
    data.qpos[:]=anchor_q;data.mocap_pos[mc]=objects['position'][-1];data.mocap_quat[mc]=objects['quaternion_wxyz'][-1];kin(model,data)
    object_rotation=data.xmat[oid].reshape(3,3)
    grip_p=object_rotation.T@(data.xpos[wrist]-data.xpos[oid])
    grip_r=object_rotation.T@data.xmat[wrist].reshape(3,3)
    data.qpos[:]=original[0];kin(model,data);initial_rotation=data.xmat[wrist].reshape(3,3).copy()
    landmarks=SourceLandmarks(model,a.alignment,a.prior,n);hashes.update(landmarks.input_sha256)
    mapping=list(json.loads(a.alignment.read_text())['mapping'].values())
    observed=landmarks.detector[:,mapping.index('right_wrist_yaw_link')]
    assert observed[:,2].min()>.5
    rotations=[Rotation.from_quat(q[[1,2,3,0]]).as_matrix() for q in objects['quaternion_wxyz']]
    span=max(Rotation.from_matrix(initial_rotation.T@rotation@grip_r).magnitude() for rotation in rotations)
    orientation_rate=min(1.,np.deg2rad(90)/fps/max(span,1e-8))
    orientation_contact=contact.copy()
    for frame in range(n-2,-1,-1):orientation_contact[frame]=max(orientation_contact[frame],orientation_contact[frame+1]-orientation_rate)
    for frame in range(1,n):orientation_contact[frame]=max(orientation_contact[frame],orientation_contact[frame-1]-orientation_rate)
    calibration_frame=120
    calibration_world=objects['position'][calibration_frame]+rotations[calibration_frame]@grip_p
    pixel=landmarks.K@(landmarks.rotation@calibration_world+landmarks.offset)
    pixel_offset=pixel[:2]/pixel[2]-observed[calibration_frame,:2]
    targets=[]
    for frame in range(n):
        rotation=rotations[frame]
        data.qpos[:]=original[frame];kin(model,data)
        camera=landmarks.rotation@data.xpos[wrist]+landmarks.offset
        ray=np.linalg.solve(landmarks.K,np.r_[observed[frame,:2]+pixel_offset,1.])
        approach=landmarks.rotation.T@(ray*(camera[2]/ray[2])-landmarks.offset)
        position=(1-contact[frame])*approach+contact[frame]*(objects['position'][frame]+rotation@grip_p)
        orientation=Slerp([0,1],Rotation.from_matrix([initial_rotation,rotation@grip_r]))([orientation_contact[frame]]).as_matrix()[0]
        targets.append((position,orientation))
    data.qpos[:]=anchor_q;data.mocap_pos[mc]=objects['position'][-1];data.mocap_quat[mc]=objects['quaternion_wxyz'][-1];kin(model,data)
    assert np.linalg.norm(data.xpos[wrist]-targets[-1][0])<1e-5
    assert Rotation.from_matrix(data.xmat[wrist].reshape(3,3)@targets[-1][1].T).magnitude()<1e-4
    candidate[:,finger_adr]=original[0,finger_adr]+contact[:,None]*(anchor_q[finger_adr]-original[0,finger_adr])
    anchor_poses=np.load(paths[12])['qpos'];accepted={}
    for index,row in enumerate(checks['results']):
        if row['endpoint_checks_pass']:accepted[int(row['frame'])]=anchor_poses[index,adr]
    assert set(accepted)=={120,160,170,190,n-1}
    accepted[0]=original[0,adr].copy();accepted[0][yaw_index]=np.clip(accepted[0][yaw_index],-np.radians(20),np.radians(20))
    ordered_frames=sorted(accepted)
    guide=np.column_stack([np.interp(np.arange(n),ordered_frames,[accepted[f][j] for f in ordered_frames]) for j in range(len(adr))])
    guide_step=float(np.degrees(abs(np.diff(guide,axis=0))).max())
    target_info.update(working_wrist_targets=[p.tolist() for p,r in targets],object_relative_wrist_position=grip_p.tolist(),
                       object_relative_wrist_rotation=grip_r.tolist(),orientation_contact_weight=orientation_contact.tolist(),
                       orientation_weight_rate_limit=orientation_rate,calibration_frame=calibration_frame,calibration_pixel_offset=pixel_offset.tolist(),
                       method='Original observation/contact cue; wrist approach reprojected for the selected fixed grasp; no scene/object change')
    (a.destination/'contact_targets.json').write_text(json.dumps(target_info,indent=2))
    (a.destination/'guide.json').write_text(json.dumps(dict(frames=ordered_frames,max_interpolated_joint_step_deg=guide_step,scope='Initialization and soft regularizer, not accepted motion'),indent=2))
    mutable_bodies = {int(model.jnt_bodyid[j]) for j in arm}
    def controllable(pair): return any(belongs(model, int(model.geom_bodyid[g]), body) for g in pair for body in mutable_bodies)
    landmarks.weight=.01
    rows = []; previous = anchor_q[adr].copy(); started = time.monotonic()
    order=list(range(n-1,-1,-1))
    assert sorted(order)==list(range(n))
    for processed_index, frame in enumerate(order):
        position,orientation=targets[frame]
        fixed = candidate[frame].copy(); data.mocap_pos[mc] = objects['position'][frame]; data.mocap_quat[mc] = objects['quaternion_wxyz'][frame]
        def residual(x):
            data.qpos[:] = fixed; data.qpos[adr] = x; kin(model, data)
            return np.r_[(data.xpos[wrist]-position)*1000, Rotation.from_matrix(data.xmat[wrist].reshape(3, 3)@orientation.T).as_rotvec()*100]
        def tilt_cos(): return float((room_rotation@data.xmat[torso].reshape(3, 3)[:, 2])[2])
        def gaps(x):
            residual(x); pairs = {}
            for c in stable_contacts(model, data):
                pair = tuple(sorted((int(c.geom1), int(c.geom2))))
                pairs[pair] = min(pairs.get(pair, float('inf')), float(c.dist))
            return pairs
        lower = model.jnt_range[arm, 0].copy(); upper = model.jnt_range[arm, 1].copy()
        lower[yaw_index]=-np.radians(20);upper[yaw_index]=np.radians(20)
        lower = np.maximum(lower, previous-np.deg2rad(3.)); upper = np.minimum(upper, previous+np.deg2rad(3.))
        def warm_residual(x):
            error=residual(x)
            excess=max(0.,np.arccos(np.clip(tilt_cos(),-1,1))-np.radians(tilt_limit_deg))
            return np.r_[error[:3], error[3:]*(.05+.95*contact[frame]), excess*1000]
        tolerance = np.r_[np.full(3, ((1-contact[frame])*.10+contact[frame]*1e-5)*1000/np.sqrt(3)), np.full(3, ((1-contact[frame])*np.pi+contact[frame]*1e-4)*100/np.sqrt(3))]
        def checked(x,solver_success=False,attempts=0):
            error=residual(x);current=gaps(x)
            depth = max([0.]+[-v for v in current.values()]); tilt = float(np.degrees(np.arccos(np.clip(tilt_cos(), -1, 1))))
            source_depth=max([0.]+[-v for pair,v in current.items() if not any(g in room['ids'] for g in pair)])
            room_depth=max([0.]+[-v for pair,v in current.items() if any(g in room['ids'] for g in pair)])
            unused_gap=min([v for pair,v in current.items() if oid in model.geom_bodyid[list(pair)] and any(model.body(int(model.geom_bodyid[g])).name.startswith('left_hand_') for g in pair)]+[.002])
            violation = max((.002-unused_gap)*1000,float(np.max(abs(error)-tolerance)), (tilt-tilt_limit_deg)*10, source_depth*1000-1e-5, room_depth*1000-1e-4)
            result = dict(unused_hand_object_gap_m_capped=unused_gap,waist_yaw_deg=float(np.degrees(x[yaw_index])),source_penetration_m=source_depth,room_proxy_penetration_m=room_depth,frame=frame, solver_success=solver_success, attempts=attempts, maximum_penetration_m=depth, torso_tilt_deg=tilt, wrist_position_error_m=float(np.linalg.norm(error[:3])/1000), wrist_rotation_error_rad=float(np.linalg.norm(error[3:])/100), constraint_violation_scaled=violation)
            return violation,x.copy(),result
        seeds=[np.clip(guide[frame],lower+1e-9,upper-1e-9),np.clip(previous,lower+1e-9,upper-1e-9)]
        best=min((checked(x) for x in seeds),key=lambda row:row[0])
        if processed_index==0 and best[0]>1e-5:
            (a.destination/'anchor_start_failure.json').write_text(json.dumps(best[2],indent=2))
            raise ValueError('Previously checked final anchor failed in the full-fit model; do not propagate an invalid seed')
        if best[0]>1e-5:
            warm=least_squares(warm_residual,best[1],bounds=(lower,upper),max_nfev=80)
            proposal=checked(warm.x)
            if proposal[0]<best[0]:best=proposal
        x=best[1].copy();known={pair for pair in gaps(x) if controllable(pair)}
        for attempt in range(3):
            if best[0]<=1e-5:break
            ordered=sorted(known)
            def clearance(x):
                current=gaps(x)
                return np.array([current.get(pair,.002)-(.002 if oid in model.geom_bodyid[list(pair)] and any(model.body(int(model.geom_bodyid[g])).name.startswith('left_hand_') for g in pair) else 0. if oid in model.geom_bodyid[list(pair)] else .00002) for pair in ordered])*1000
            def objective(x):
                error=residual(x)
                image_cost,_=landmarks.evaluate(model,data,frame,model.jnt_dofadr[arm])
                return .001*float(error[:3]@error[:3])+(.00005+.00095*contact[frame])*float(error[3:]@error[3:])+.5*float((x-previous)@(x-previous))+.5*float((x-guide[frame])@(x-guide[frame]))+20*x[yaw_index]**2+10*(1-tilt_cos())+image_cost
            constraints=[dict(type='ineq',fun=lambda x:np.r_[tolerance-residual(x),tolerance+residual(x)]),dict(type='ineq',fun=lambda x:(residual(x),tilt_cos()-np.cos(np.radians(tilt_limit_deg)))[1])]
            if ordered:constraints.append(dict(type='ineq',fun=clearance))
            fit=minimize(objective,x,method='SLSQP',bounds=list(zip(lower,upper)),constraints=constraints,options=dict(maxiter=80,ftol=1e-9,eps=1e-6))
            proposal=checked(fit.x,bool(fit.success),attempt+1)
            known.update(pair for pair in gaps(fit.x) if controllable(pair))
            if proposal[0]<best[0]:best=proposal
            x=best[1].copy()
        _, previous, row = best; candidate[frame, adr] = previous; rows.append(row)
        if frame % 10 == 0 or frame == n-1:
            progress = dict(processed_frames=processed_index+1,frame=frame, frames=n, elapsed_seconds=time.monotonic()-started, failed_frames=sum(r['constraint_violation_scaled'] > 1e-5 for r in rows), latest=row)
            (a.destination/'progress.json').write_text(json.dumps(progress, indent=2)); print(json.dumps(progress), flush=True)
            np.savez(a.destination/'motion_checkpoint.tmp.npz',qpos=candidate,fps=fps,fitted_frames=np.array([r['frame'] for r in rows]))
            (a.destination/'motion_checkpoint.tmp.npz').replace(a.destination/'motion_checkpoint.npz')
    assert np.isfinite(candidate).all()
    for path,digest in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    for item in a.source.iterdir():
        if item.name in ('scene.xml','object_motion.npz','human_parameters.npz','scene_parameters.json','retarget_receipt.json','hand_model.json','environment','bottle_parameters.json'):
            (a.destination/item.name).symlink_to(item.resolve(),target_is_directory=item.is_dir())
    values.update(qpos=candidate,root_translation=candidate[:,:3],root_quaternion_wxyz=candidate[:,3:7],joint_positions=candidate[:,7:]);values.pop('body_positions',None)
    np.savez(a.destination/'g1_motion.npz',**values)
    (a.destination/'frame_checks.json').write_text(json.dumps(sorted(rows,key=lambda row:row['frame']),indent=2))
    receipt=dict(candidate_only=True,accepted=False,source=str(a.source.resolve()),prior=str(a.prior.resolve()),input_sha256=hashes,
                 object_scene_camera_unchanged=True,constant_additional_root_displacement_m=delta.tolist(),
                 root_orientation_and_leg_joints_unchanged_from_grounded_parent=True,source_observations_and_contact_cue_unchanged=True,
                 wrist_targets_recomputed_for_selected_fixed_grasp=True,waist_yaw_limit_deg=20,torso_tilt_limit_deg=tilt_limit_deg,
                 idle_arm_posture_source='Selected independently checked anchor, constant throughout trajectory',unused_hand_object_clearance_m=.002,
                 solve_order='Backward from checked final grasp; bounded steps and best checked seed retained after failed solves',
                 initialization_guide_step_deg=guide_step,frames=n,failed_frame_checks=sum(r['constraint_violation_scaled']>1e-5 for r in rows),
                 max_joint_step_deg=float(np.degrees(abs(np.diff(candidate[:,7:],axis=0))).max()),room_proxy_coverage=room['coverage'],
                 output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
                 pending=['Full synchronized source/alternate comparison','Independent120Hz collisions and support','Continuity and all-frame grasp checks','Source semantics; no dynamics certificate'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(dict(complete=True,accepted=False,frames=n,failed_frame_checks=receipt['failed_frame_checks'])),flush=True)


if __name__=='__main__':main()
