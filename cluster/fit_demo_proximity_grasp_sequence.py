"""Continuous proximity-driven approach/grasp candidate; no phase labels or object weld."""
import argparse, hashlib, json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp
from fit_demo_dreamcontrol_hands import kin, belongs
from demo_box_separation import stable_contacts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','grasp','orbit','destination'):p.add_argument(key,type=Path)
    a=p.parse_args();source=a.source.resolve()
    files=[source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz')]+[a.grasp/'polished_pose.npz',a.grasp/'pose_polish.json',a.orbit/'reachability.json',a.orbit/'independent_poses.npz']
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    receipt=json.loads(files[4].read_text());assert receipt['single_pose_checks_pass']
    m=mujoco.MjModel.from_xml_path(str(files[0]));m.opt.disableflags=0;d=mujoco.MjData(m)
    values=dict(np.load(files[1]));original=values['qpos'];objects=np.load(files[2]);held=np.load(files[3])['qpos']
    orbit=json.loads(files[5].read_text());assert orbit['complete'] and orbit['grasp_axis_rotation_enabled']
    sparse=np.load(files[6]);order=np.argsort(sparse['source_frames']);frames=sparse['source_frames'][order]
    angles=np.unwrap([r['grasp_axis_rotation_radians'] for r in sorted(orbit['rows'],key=lambda r:r['frame'])])
    phase_angle=np.interp(np.arange(len(original)),frames,angles)
    oid=m.body('demo_object').id;mc=int(m.body_mocapid[oid]);wrist=m.body('right_wrist_yaw_link').id;pelvis=m.body('pelvis').id
    joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(tuple('right_'+s for s in ('shoulder_','elbow_','wrist_','hand_'))) and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    qa=m.jnt_qposadr[joints];assert len(joints)==14
    fingers=np.array([k for k,j in enumerate(joints) if '_hand_' in m.joint(j).name]);arm=np.array([k for k in range(14) if k not in fingers])
    lo=m.jnt_range[joints,0];hi=m.jnt_range[joints,1]
    hand=[g for g in range(m.ngeom) if m.geom_contype[g] and m.body(int(m.geom_bodyid[g])).name.startswith('right_hand_')]
    obj=[g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g]==oid]
    robot={g for g in range(m.ngeom) if belongs(m,int(m.geom_bodyid[g]),pelvis) and m.geom_contype[g]}
    mutable=sorted(g for g in robot if m.body(int(m.geom_bodyid[g])).name.startswith(tuple('right_'+s for s in ('shoulder_','elbow_','wrist_','hand_'))))
    local=receipt['object_relative_wrist'];local_pos=np.array(local['position']);local_R=np.array(local['rotation'])
    targets=[];rotations=[];weights=[];gaps=[]
    d.qpos[:]=held;kin(m,d)
    reach=float(max(np.linalg.norm(d.geom_xpos[g]-d.xpos[wrist])+m.geom_rbound[g] for g in hand))
    for f,q in enumerate(original):
        d.qpos[:]=q;d.mocap_pos[mc]=objects['position'][f];d.mocap_quat[mc]=objects['quaternion_wxyz'][f];kin(m,d)
        gap=float(min(mujoco.mj_geomDistance(m,d,g,h,.5,None) for g in hand for h in obj));gaps.append(gap)
        t=float(np.clip(1-max(gap,0)/reach,0,1));w=t*t*(3-2*t);weights.append(w)
        R=d.xmat[oid].reshape(3,3);base=R@local_pos+d.xpos[oid];goal_R=R@local_R
        first,last=[d.geom_xpos[m.geom(f'fitted_bottle_frustum_{i}').id].copy() for i in (0,39)]
        center=(first+last)/2;axis=last-first;axis/=np.linalg.norm(axis)
        turn=Rotation.from_rotvec(axis*phase_angle[f]).as_matrix();base=center+turn@(base-center);goal_R=turn@goal_R
        start=d.xpos[wrist].copy();old_R=d.xmat[wrist].reshape(3,3).copy()
        v0=start-center;v1=base-center;z0=v0@axis;z1=v1@axis;r0=v0-axis*z0;r1=v1-axis*z1
        n0,n1=np.linalg.norm(r0),np.linalg.norm(r1)
        angle=np.arctan2(axis@np.cross(r0,r1),r0@r1)
        radial=Rotation.from_rotvec(axis*angle*w).apply(r0/max(n0,1e-9))*((1-w)*n0+w*n1)
        targets.append(center+radial+axis*((1-w)*z0+w*z1))
        rotations.append(Slerp([0,1],Rotation.from_matrix([old_R,goal_R]))([w]).as_matrix()[0])
    proposed=original.copy();rows=[];previous_delta=held[qa]-original[-1,qa]
    a.destination.mkdir(parents=True,exist_ok=False)
    for iteration,f in enumerate(range(len(weights)-1,-1,-1)):
        w=weights[f]
        d.mocap_pos[mc]=objects['position'][f];d.mocap_quat[mc]=objects['quaternion_wxyz'][f]
        finger_target=(1-w)*original[f,qa[fingers]]+w*held[qa[fingers]]
        # Continue backward from the independently validated terminal grasp.
        # This keeps the endpoint's IK branch as the continuation boundary;
        # targets, objectives and joint limits remain unchanged.
        start=original[f,qa]+previous_delta
        def state(x):
            d.qpos[:]=original[f];d.qpos[qa]=x;kin(m,d)
            pos=d.xpos[wrist]-targets[f];rot=Rotation.from_matrix(rotations[f]@d.xmat[wrist].reshape(3,3).T).as_rotvec()
            depth={g:0. for g in mutable};worst=0.
            for c in stable_contacts(m,d):
                if int(c.geom1) in robot or int(c.geom2) in robot:worst=max(worst,-float(c.dist))
                for g in (int(c.geom1),int(c.geom2)):
                    if g in depth:depth[g]=max(depth[g],.00002-float(c.dist))
            return pos,rot,np.array(list(depth.values())),worst
        def residual(x):
            pos,rot,depth,_=state(x);delta=x-original[f,qa]
            return np.r_[pos*1000,rot*200,(x[fingers]-finger_target)*50,delta[arm]*(1+9*(1-w)),
                         (delta-previous_delta)*5,depth*5000]
        if w==0:
            x=original[f,qa].copy();success=True
        else:
            fit=least_squares(residual,np.clip(start,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=80,diff_step=1e-4)
            x=fit.x;success=bool(fit.success)
        pos,rot,depth,worst=state(x);proposed[f]=d.qpos;previous_delta=x-original[f,qa]
        row=dict(frame=f,proximity_weight=w,source_gap_m=gaps[f],position_error_m=float(np.linalg.norm(pos)),rotation_error_rad=float(np.linalg.norm(rot)),maximum_penetration_m=worst,solver_success=success)
        rows.append(row)
        if f%10==0 or f==len(original)-1:
            (a.destination/'progress.json').write_text(json.dumps(dict(complete=False,frames_done=iteration+1,continuation_direction='backward',rows=sorted(rows,key=lambda r:r['frame'])),indent=2));print('PROXIMITY_SEQUENCE',json.dumps(row),flush=True)
    unchanged=np.ones(m.nq,bool);unchanged[qa]=False;assert np.array_equal(proposed[:,unchanged],original[:,unchanged])
    for p,h in hashes.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    for name in ('scene.xml','object_motion.npz','human_parameters.npz','scene_parameters.json','retarget_receipt.json','hand_model.json','manual_path_edits.json','environment','bottle_parameters.json'):
        if (source/name).exists():(a.destination/name).symlink_to((source/name).resolve(),target_is_directory=(source/name).is_dir())
    values.update(qpos=proposed,root_translation=proposed[:,:3],root_quaternion_wxyz=proposed[:,3:7],joint_positions=proposed[:,7:]);values.pop('body_positions',None)
    for key in ('foot_contact','orientation_errors_radians','fit_errors_m'):
        if key in values:values['inherited_'+key]=values.pop(key)
    np.savez(a.destination/'g1_motion.npz',**values)
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(dict(candidate_only=True,accepted=False,input_sha256=hashes,
        output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
        frames=len(proposed),changed_joint_names=[m.joint(j).name for j in joints],root_object_left_arm_legs_torso_unchanged=True,
        proximity_reach_m=reach,frame_fits=sorted(rows,key=lambda r:r['frame']),max_joint_step_rad=float(abs(np.diff(proposed[:,qa],axis=0)).max()),
        objective='Continuous source hand/object gap smoothstep; cylindrical approach; wrist, finger and delta-continuity targets plus collision penalties; no phase labels',
        initialization='Backward continuation from validated terminal grasp; next-frame joint correction applied to current source',
        pending=['Dense source/detailed-room collision audit','Static support along contact','Source-image alignment','Start-middle-end source/alternate render review']),indent=2))


if __name__=='__main__':main()
