"""Reduce arm configuration jumps while strongly preserving observed hand poses.

Candidate only. The interval endpoints and all non-arm state remain exact.
Independent collision, grasp-support and image checks are required afterwards.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    p.add_argument('--interval',nargs=2,type=int,required=True)
    a=p.parse_args();start,end=a.interval
    paths=[a.source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz')]
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m)
    values=dict(np.load(paths[1]));original=values['qpos'];assert 0<=start and start+2<end<len(original)
    joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(('right_shoulder_','right_elbow_','right_wrist_'))]
    assert len(joints)==7 and all(m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE for j in joints)
    adr=m.jnt_qposadr[joints];wrist=m.body('right_wrist_yaw_link').id
    fixed=original[start:end+1].copy();targets=[]
    for q in fixed:
        d.qpos[:]=q;mujoco.mj_kinematics(m,d)
        targets.append((d.xpos[wrist].copy(),d.xmat[wrist].reshape(3,3).copy()))
    lo=np.tile(m.jnt_range[joints,0],len(fixed)-2);hi=np.tile(m.jnt_range[joints,1],len(fixed)-2)
    a.destination.mkdir(parents=True,exist_ok=False);calls=0;began=time.time()
    def poses(x):
        q=fixed.copy();q[1:-1,adr]=x.reshape(-1,7);return q
    def errors(q):
        positions=[];rotations=[]
        for pose,(pos,rot) in zip(q,targets):
            d.qpos[:]=pose;mujoco.mj_kinematics(m,d)
            positions.append(d.xpos[wrist]-pos)
            rotations.append(Rotation.from_matrix(d.xmat[wrist].reshape(3,3)@rot.T).as_rotvec())
        return np.array(positions),np.array(rotations)
    def residual(x):
        nonlocal calls
        q=poses(x);pos,rot=errors(q);arm=q[:,adr];calls+=1
        if calls%100==0:
            r=dict(complete=False,calls=calls,elapsed_seconds=time.time()-began,
                   max_wrist_position_error_m=float(np.linalg.norm(pos,axis=1).max()),
                   max_wrist_rotation_error_deg=float(np.degrees(np.linalg.norm(rot,axis=1).max())),
                   max_arm_step_deg=float(np.degrees(abs(np.diff(arm,axis=0)).max())))
            (a.destination/'progress.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
        return np.r_[pos.ravel()*1e5,rot.ravel()*1e4,np.diff(arm,axis=0).ravel(),
                     np.diff(arm,n=2,axis=0).ravel()*10,(arm-fixed[:,adr]).ravel()*.1]
    def jacobian(x):
        base=residual(x);jac=np.empty((len(base),len(x)))
        for j in range(len(x)):
            delta=.0001 if x[j]+.0001<=hi[j] else -.0001
            assert lo[j]<=x[j]+delta<=hi[j]
            y=x.copy();y[j]+=delta;jac[:,j]=(residual(y)-base)/delta
        return jac
    result=least_squares(residual,fixed[1:-1,adr].ravel(),jac=jacobian,bounds=(lo,hi),max_nfev=100)
    candidate=original.copy();candidate[start:end+1]=poses(result.x)
    assert np.array_equal(candidate[:start+1],original[:start+1]) and np.array_equal(candidate[end:],original[end:])
    unchanged=np.ones(m.nq,bool);unchanged[adr]=False
    assert np.array_equal(candidate[:,unchanged],original[:,unchanged])
    for path,h in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    for name in ('scene.xml','object_motion.npz','human_parameters.npz','scene_parameters.json','retarget_receipt.json','hand_model.json','manual_path_edits.json','environment','bottle_parameters.json'):
        path=a.source/name
        if path.exists():(a.destination/name).symlink_to(path.resolve(),target_is_directory=path.is_dir())
    values.update(qpos=candidate,root_translation=candidate[:,:3],root_quaternion_wxyz=candidate[:,3:7],joint_positions=candidate[:,7:]);values.pop('body_positions',None)
    np.savez(a.destination/'g1_motion.npz',**values);pos,rot=errors(candidate[start:end+1])
    receipt=dict(candidate_only=True,accepted=False,input_sha256=hashes,source=str(a.source.resolve()),
        output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
        changed_joint_names=[m.joint(j).name for j in joints],frame_range=[start+1,end-1],
        interval_endpoints_unchanged=True,root_fingers_other_joints_object_unchanged=True,
        objective='Strong original world wrist pose preservation plus joint velocity/acceleration regularization',
        max_wrist_position_error_m=float(np.linalg.norm(pos,axis=1).max()),
        max_wrist_rotation_error_deg=float(np.degrees(np.linalg.norm(rot,axis=1).max())),
        previous_interval_max_step_deg=float(np.degrees(abs(np.diff(fixed[:,adr],axis=0)).max())),
        candidate_interval_max_step_deg=float(np.degrees(abs(np.diff(candidate[start:end+1,adr],axis=0)).max())),
        solver_success=bool(result.success),solver_message=str(result.message),elapsed_seconds=time.time()-began,
        pending=['Independent source and detailed-room collisions','Static grasp support','Source-camera alignment','Three-frame evidence','Full-clip validation'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
