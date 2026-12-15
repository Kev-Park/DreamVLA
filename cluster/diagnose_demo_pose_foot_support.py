"""Correct measured isolated-pose foot gaps while preserving root and hand pose.

Uses the registered room's upward direction and verified single-pose evidence.
Does not modify a trajectory or establish dynamic support/balance.
"""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import kin
from demo_box_separation import stable_contacts
from audit_demo_primitive_grasp import evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','pose','registration','room_audit','destination'):p.add_argument(name,type=Path)
    a=p.parse_args();paths=[a.source/x for x in ('scene.xml','g1_motion.npz','object_motion.npz')]+[a.pose,a.registration,a.room_audit]
    hashes={str(x.resolve()):hashlib.sha256(x.read_bytes()).hexdigest() for x in paths}
    audit=json.loads(a.room_audit.read_text());saved=np.load(a.pose);frame=int(saved['source_frame'])
    assert audit['single_pose_only'] and audit['source_frame']==frame
    for x in paths[:4]:assert audit['input_sha256'][str(x.resolve())]==hashes[str(x.resolve())]
    up=np.asarray(json.loads(a.registration.read_text())['rigid_transform']['rotation']).T@np.array([0.,0.,1.])
    m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m);m.opt.disableflags=0;m.opt.ccd_tolerance=1e-10;m.opt.ccd_iterations=200
    pose=saved['qpos'].copy();original=pose.copy();objects=np.load(paths[2]);oid=m.body('demo_object').id;mc=m.body_mocapid[oid]
    d.mocap_pos[mc]=objects['position'][frame];d.mocap_quat[mc]=objects['quaternion_wxyz'][frame]
    rows=[];modified=[]
    for side in ('left','right'):
        gap=float(audit['foot_support']['summary'][side]['minimum_gap_m'])
        if 0<=gap<=.0002:continue
        assert abs(gap)<.03,'Foot gap exceeds diagnosed local correction range'
        joints=[j for j in range(m.njnt) if m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE and m.joint(j).name.startswith(tuple(side+'_'+x for x in ('hip_','knee_','ankle_')))]
        assert len(joints)==6;adr=m.jnt_qposadr[joints];foot=m.body(side+'_ankle_roll_link').id
        d.qpos[:]=pose;kin(m,d);target=d.xpos[foot]+up*(.0001-gap);orientation=d.xmat[foot].reshape(3,3).copy()
        def residual(x):
            d.qpos[:]=pose;d.qpos[adr]=x;kin(m,d)
            return np.r_[(d.xpos[foot]-target)*1000,Rotation.from_matrix(d.xmat[foot].reshape(3,3)@orientation.T).as_rotvec()*100]
        fit=least_squares(residual,pose[adr],bounds=(m.jnt_range[joints,0],m.jnt_range[joints,1]),max_nfev=200,ftol=1e-12,xtol=1e-12,gtol=1e-12)
        error=residual(fit.x);pose=d.qpos.copy();modified.extend(map(int,adr))
        rows.append(dict(side=side,original_gap_m=gap,target_displacement_m=(up*(.0001-gap)).tolist(),position_error_m=float(np.linalg.norm(error[:3])/1000),orientation_error_rad=float(np.linalg.norm(error[3:])/100)))
    unchanged=np.ones(m.nq,bool);unchanged[modified]=False
    assert np.array_equal(pose[unchanged],original[unchanged])
    d.qpos[:]=pose;kin(m,d);depth=max([0.]+[-float(c.dist) for c in stable_contacts(m,d)]);support=evaluate(m,d,oid)
    for path,digest in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    a.destination.mkdir(parents=True,exist_ok=False)
    np.savez(a.destination/'supported_pose.npz',qpos=pose,source_frame=frame)
    report=dict(complete=True,trajectory_modified=False,accepted_trajectory=False,source_frame=frame,input_sha256=hashes,foot_corrections=rows,
                root_and_upper_body_unchanged=True,source_maximum_penetration_m=depth,static_gravity_feasible=support['gravity_feasible'],
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),pending=['Independent detailed-room and foot-support audit','Visual review','Full trajectory continuity and dynamics remain unverified'])
    (a.destination/'foot_support_correction.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
