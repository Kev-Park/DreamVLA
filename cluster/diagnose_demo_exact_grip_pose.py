"""Check exact transport of an independently verified grip at one target frame.

Keeps the target body/root/legs and object fixed; changes only the working arm
and fingers. Diagnostic only, with independent source collision/support checks.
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
    for key in ('source','grasp','destination'):p.add_argument(key,type=Path)
    p.add_argument('--frame',type=int,required=True);a=p.parse_args()
    paths=[a.source/name for name in ('scene.xml','g1_motion.npz','object_motion.npz')]
    paths += [a.grasp/'pose_polish.json',a.grasp/'polished_pose.npz',a.grasp/'independent_grasp/manifold_grasp.json']
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    report=json.loads(paths[3].read_text());check=json.loads(paths[5].read_text())
    assert report['single_pose_checks_pass'] and check['gravity_feasible']
    for path in [paths[0],paths[2]]:
        assert report['input_sha256'][str(path.resolve())]==hashes[str(path.resolve())]
    assert check['input_sha256'][str(paths[4].resolve())]==hashes[str(paths[4].resolve())]
    m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m)
    m.opt.disableflags=0;m.opt.ccd_tolerance=1e-10;m.opt.ccd_iterations=200
    m.geom_margin[:]=np.maximum(m.geom_margin,.001)
    seed=np.load(paths[1])['qpos'][a.frame].copy();grip=np.load(paths[4])['qpos'];obj=np.load(paths[2])
    oid=m.body('demo_object').id;mc=m.body_mocapid[oid]
    d.mocap_pos[mc]=obj['position'][a.frame];d.mocap_quat[mc]=obj['quaternion_wxyz'][a.frame]
    d.qpos[:]=seed;kin(m,d);rotation=d.xmat[oid].reshape(3,3).copy()
    relative=report['object_relative_wrist'];target=d.xpos[oid]+rotation@np.asarray(relative['position'])
    orientation=rotation@np.asarray(relative['rotation']);wrist=m.body('right_wrist_yaw_link').id
    arm=[j for j in range(m.njnt) if m.joint(j).name.startswith(('right_shoulder_','right_elbow_','right_wrist_')) and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    fingers=[j for j in range(m.njnt) if m.joint(j).name.startswith('right_hand_') and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    assert len(arm)==len(fingers)==7
    seed[m.jnt_qposadr[fingers]]=grip[m.jnt_qposadr[fingers]];adr=m.jnt_qposadr[arm]
    def residual(x):
        d.qpos[:]=seed;d.qpos[adr]=x;kin(m,d)
        return np.r_[(d.xpos[wrist]-target)*1000,Rotation.from_matrix(d.xmat[wrist].reshape(3,3)@orientation.T).as_rotvec()*100]
    result=least_squares(residual,np.clip(seed[adr],m.jnt_range[arm,0],m.jnt_range[arm,1]),bounds=(m.jnt_range[arm,0],m.jnt_range[arm,1]),max_nfev=400,ftol=1e-12,xtol=1e-12,gtol=1e-12)
    error=residual(result.x);pose=d.qpos.copy();depth=max([0.]+[-float(c.dist) for c in stable_contacts(m,d)])
    support=evaluate(m,d,oid)
    for path,digest in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    a.destination.mkdir(parents=True,exist_ok=False)
    np.savez(a.destination/'exact_grip_pose.npz',qpos=pose,source_frame=a.frame)
    result=dict(complete=True,trajectory_modified=False,accepted_trajectory=False,frame=a.frame,input_sha256=hashes,
                wrist_position_error_m=float(np.linalg.norm(error[:3])/1000),wrist_orientation_error_rad=float(np.linalg.norm(error[3:])/100),
                source_maximum_penetration_m=depth,static_gravity_feasible=support['gravity_feasible'],support=support,
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),limitations=['Single pose only; no temporal or full-room clearance certification.'])
    (a.destination/'exact_grip_pose.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ['frame','wrist_position_error_m','wrist_orientation_error_rad','source_maximum_penetration_m','static_gravity_feasible']}))


if __name__=='__main__':main()
