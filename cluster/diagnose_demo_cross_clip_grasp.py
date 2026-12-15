"""Test a previously checked bottle grasp on another clip, as isolated poses.

No trajectory is changed. Object-centered wrist transforms and named finger
joints transfer; target object geometry, root and environment stay fixed.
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
from audit_demo_manifold_grasp import evaluate, controls


def bottle_frame(m, d):
    first = d.geom_xpos[m.geom('fitted_bottle_frustum_0').id].copy()
    last = d.geom_xpos[m.geom('fitted_bottle_frustum_39').id].copy()
    z = last-first; z /= np.linalg.norm(z)
    x = d.xmat[m.body('demo_object').id].reshape(3,3)[:,0].copy()
    x -= z*(z@x); x /= np.linalg.norm(x)
    return (first+last)/2, np.column_stack([x,np.cross(z,x),z])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source','donor','donor_grasp','destination'):
        p.add_argument(name,type=Path)
    p.add_argument('--frame',type=int,required=True)
    a = p.parse_args()
    report=json.loads((a.donor_grasp/'pose_polish.json').read_text())
    assert report['single_pose_checks_pass']
    paths=[folder/name for folder in (a.source,a.donor) for name in ('scene.xml','g1_motion.npz','object_motion.npz')]
    paths += [a.donor_grasp/'pose_polish.json',a.donor_grasp/'polished_pose.npz']
    hashes={str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    for name in ('scene.xml','g1_motion.npz','object_motion.npz'):
        f=(a.donor/name).resolve()
        assert report['input_sha256'][str(f)]==hashes[str(f)]
    m=mujoco.MjModel.from_xml_path(str(a.source/'scene.xml'));m.opt.disableflags=0;d=mujoco.MjData(m)
    donor=mujoco.MjModel.from_xml_path(str(a.donor/'scene.xml'));donor.opt.disableflags=0;dd=mujoco.MjData(donor)
    objects=np.load(a.source/'object_motion.npz');donor_objects=np.load(a.donor/'object_motion.npz')
    oid=m.body('demo_object').id;mc=int(m.body_mocapid[oid]);dm=int(donor.body_mocapid[donor.body('demo_object').id])
    seed=np.load(a.source/'g1_motion.npz')['qpos'][a.frame].copy()
    held=np.load(a.donor_grasp/'polished_pose.npz')['qpos']
    dd.qpos[:]=held;dd.mocap_pos[dm]=donor_objects['position'][report['source_frame']];dd.mocap_quat[dm]=donor_objects['quaternion_wxyz'][report['source_frame']];kin(donor,dd)
    center,basis=bottle_frame(donor,dd);dw=donor.body('right_wrist_yaw_link').id
    relative_position=basis.T@(dd.xpos[dw]-center);relative_rotation=basis.T@dd.xmat[dw].reshape(3,3)
    d.qpos[:]=seed;d.mocap_pos[mc]=objects['position'][a.frame];d.mocap_quat[mc]=objects['quaternion_wxyz'][a.frame];kin(m,d)
    target_center,target_basis=bottle_frame(m,d)
    fingers=[j for j in range(m.njnt) if m.joint(j).name.startswith('right_hand_') and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    arm=[j for j in range(m.njnt) if m.joint(j).name.startswith(('right_shoulder_','right_elbow_','right_wrist_')) and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    assert len(fingers)==7 and len(arm)==7
    for j in fingers:
        other=donor.joint(m.joint(j).name).id
        seed[m.jnt_qposadr[j]]=held[donor.jnt_qposadr[other]]
    qa=m.jnt_qposadr[arm];wrist=m.body('right_wrist_yaw_link').id
    a.destination.mkdir(parents=True,exist_ok=False)
    rows=[];poses=[]
    for angle in np.linspace(-np.pi,np.pi,9)[:-1]:
        turn=Rotation.from_euler('z',angle).as_matrix()
        position=target_center+target_basis@turn@relative_position
        rotation=target_basis@turn@relative_rotation
        def residual(x):
            d.qpos[:]=seed;d.qpos[qa]=x;kin(m,d)
            return np.r_[(d.xpos[wrist]-position)*1000,
                         Rotation.from_matrix(d.xmat[wrist].reshape(3,3)@rotation.T).as_rotvec()*100,
                         (x-seed[qa])*.01]
        fit=least_squares(residual,np.clip(seed[qa],m.jnt_range[arm,0]+1e-8,m.jnt_range[arm,1]-1e-8),bounds=(m.jnt_range[arm,0],m.jnt_range[arm,1]),max_nfev=180)
        error=residual(fit.x);pose=d.qpos.copy()
        depth=max([0.]+[-float(c.dist) for c in stable_contacts(m,d)])
        support=evaluate(m,d,oid)
        row=dict(orbit_rad=float(angle),position_error_m=float(np.linalg.norm(error[:3])/1000),rotation_error_rad=float(np.linalg.norm(error[3:6])/100),max_source_penetration_m=depth,gravity_feasible=support['gravity_feasible'],contacts=support['contacts'],solver_success=bool(fit.success))
        rows.append(row);poses.append(pose)
        (a.destination/'progress.json').write_text(json.dumps(rows,indent=2))
        print(json.dumps({k:v for k,v in row.items() if k!='contacts'}),flush=True)
    for path,digest in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    np.savez(a.destination/'diagnostic_poses.npz',qpos=np.array(poses),source_frame=a.frame)
    (a.destination/'cross_clip_grasp.json').write_text(json.dumps(dict(complete=True,trajectory_modified=False,accepted=False,source_frame=a.frame,input_sha256=hashes,controls=controls(),trials=rows,limitations=['Isolated endpoint poses only, no temporal or full-room certification.','Axisymmetric grasp-orbit hypothesis; target geometry unchanged, no scaling.','Transferred fingers are not assumed valid; native static support is checked independently.']),indent=2))


if __name__=='__main__':
    main()
