"""Locally remove intersections from a diagnostic grip with its wrist fixed."""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from audit_demo_primitive_grasp import evaluate
from demo_box_separation import stable_contacts
from fit_demo_dreamcontrol_hands import kin


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','diagnostic','registration','destination'):p.add_argument(name,type=Path)
    a=p.parse_args()
    paths=[a.source/name for name in ('scene.xml','g1_motion.npz','object_motion.npz')]
    paths += [a.diagnostic/'diagnostic_pose.npz',a.diagnostic/'diagnostic_selection.json',a.registration,Path(__file__)]
    hashes={str(path.resolve()):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m)
    m.opt.disableflags=0;m.opt.ccd_tolerance=1e-10;m.opt.ccd_iterations=200
    m.geom_margin[:]=np.maximum(m.geom_margin,.002);m.pair_margin[:]=np.maximum(m.pair_margin,.002)
    saved=np.load(paths[3]);q=saved['qpos'];frame=int(saved['source_frame']);obj=np.load(paths[2])
    rr=np.asarray(json.loads(a.registration.read_text())['rigid_transform']['rotation'])
    oid=m.body('demo_object').id;mc=m.body_mocapid[oid];wrist=m.body('right_wrist_yaw_link').id;torso=m.body('torso_link').id
    d.qpos[:]=q;d.mocap_pos[mc]=obj['position'][frame];d.mocap_quat[mc]=obj['quaternion_wxyz'][frame];kin(m,d)
    target=d.xpos[wrist].copy();rotation=d.xmat[wrist].reshape(3,3).copy()
    joints=[j for j in range(m.njnt) if m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE and m.joint(j).name.startswith(('waist_','right_shoulder_','right_elbow_','right_wrist_','right_hand_'))]
    adr=m.jnt_qposadr[joints];assert len(joints)==17
    radius=np.array([np.radians(2 if 'hand_' in m.joint(j).name else 10) for j in joints])
    lo=np.maximum(-radius,m.jnt_range[joints,0]-q[adr]);hi=np.minimum(radius,m.jnt_range[joints,1]-q[adr])
    yaw=joints.index(m.joint('waist_yaw_joint').id)
    lo[yaw]=max(lo[yaw],-np.radians(20)-q[adr[yaw]]);hi[yaw]=min(hi[yaw],np.radians(20)-q[adr[yaw]])
    def inspect(x):
        d.qpos[:]=q;d.qpos[adr]+=x;kin(m,d)
        errors=np.r_[(d.xpos[wrist]-target)*1000,Rotation.from_matrix(d.xmat[wrist].reshape(3,3)@rotation.T).as_rotvec()*100]
        gaps={}
        for c in stable_contacts(m,d):
            pair=tuple(sorted((int(c.geom1),int(c.geom2))));gaps[pair]=min(gaps.get(pair,np.inf),float(c.dist))
        cosine=float((rr@d.xmat[torso].reshape(3,3)[:,2])[2])
        return errors,gaps,cosine
    x=np.zeros(len(joints));known=set(inspect(x)[1]);rounds=[];best=None
    a.destination.mkdir(parents=True,exist_ok=False)
    for iteration in range(6):
        pairs=sorted(known)
        def constraints(x):
            _,gaps,cosine=inspect(x)
            return np.r_[[gaps.get(pair,.002)*1000 for pair in pairs],(cosine-np.cos(np.radians(10)))*100]
        fit=minimize(lambda x:float(x@x),x,method='SLSQP',bounds=list(zip(lo,hi)),
                     constraints=[dict(type='eq',fun=lambda x:inspect(x)[0]),dict(type='ineq',fun=constraints)],
                     options=dict(maxiter=180,ftol=1e-12,eps=1e-7))
        errors,gaps,cosine=inspect(fit.x);depth=max([0.]+[-g for g in gaps.values()])
        violation=max(depth*1000,float(abs(errors).max()),max(0.,-constraints(fit.x).min()))
        if best is None or violation<best[0]:best=(violation,fit.x.copy())
        x=best[1].copy();known.update(gaps)
        row=dict(iteration=iteration,solver_success=bool(fit.success),maximum_penetration_m=depth,
                 wrist_error_m=float(np.linalg.norm(errors[:3])/1000),wrist_rotation_error_rad=float(np.linalg.norm(errors[3:])/100),
                 torso_tilt_deg=float(np.degrees(np.arccos(np.clip(cosine,-1,1)))),violation_scaled=violation)
        rounds.append(row);print(json.dumps(row),flush=True)
        if violation<1e-6:break
    errors,gaps,cosine=inspect(x);pose=d.qpos.copy();support=evaluate(m,d,oid)
    depth=max([0.]+[-g for g in gaps.values()]);tilt=float(np.degrees(np.arccos(np.clip(cosine,-1,1))))
    passed=depth<=1e-8 and np.linalg.norm(errors[:3])<=.01 and np.linalg.norm(errors[3:])<=.01 and tilt<=10.000001 and bool(support['gravity_feasible'])
    for path,digest in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    np.savez(a.destination/'exact_grip_pose.npz',qpos=pose,source_frame=frame)
    report=dict(single_pose_checks_pass=passed,accepted_trajectory=False,source_frame=frame,maximum_penetration_m=depth,
                torso_tilt_deg=tilt,static_gravity_feasible=bool(support['gravity_feasible']),support=support,
                root_legs_object_unchanged=True,rounds=rounds,input_sha256=hashes,
                joint_changes_rad=dict(zip([m.joint(j).name for j in joints],map(float,x))),
                pending=['Independent detailed-room and foot-support checks','Visual inspection','Full trajectory reconstruction and audits'])
    (a.destination/'exact_grip_pose.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(complete=True,single_pose_checks_pass=passed)),flush=True)


if __name__=='__main__':main()
