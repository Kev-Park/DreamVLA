"""Independently check a saved canonical grasp and derive its original-world wrist target."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from audit_demo_manifold_grasp import evaluate, controls
from fit_demo_dreamcontrol_hands import kin


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('search','destination'):p.add_argument(key,type=Path)
    p.add_argument('--trial',type=int,required=True)
    a=p.parse_args();checks=controls()
    report_path=a.search/'report.json';params_path=a.search/'canonical_parameters.npz'
    report=json.loads(report_path.read_text());assert report['complete']
    for path,h in report['input_sha256'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    paths={Path(p).name:Path(p) for p in report['input_sha256']}
    m=mujoco.MjModel.from_xml_path(str(paths['scene.xml']));d=mujoco.MjData(m)
    q=np.load(paths['g1_motion.npz'])['qpos'][report['frame']];o=np.load(paths['object_motion.npz']);frame=report['frame']
    oid=m.body('demo_object').id;mc=int(m.body_mocapid[oid]);d.qpos[:]=q
    original_pos=o['position'][frame];d.mocap_pos[mc]=original_pos;d.mocap_quat[mc]=o['quaternion_wxyz'][frame];kin(m,d)
    center=(d.geom_xpos[m.geom('fitted_bottle_frustum_0').id]+d.geom_xpos[m.geom('fitted_bottle_frustum_39').id])/2
    wrist=m.body('right_wrist_yaw_link').id;origin=d.xpos[wrist].copy();R=d.xmat[wrist].reshape(3,3).copy()
    delta=np.array(report['diagnostic_object_rotation_world']);x=np.load(params_path)['parameters'][a.trial]
    target_center=origin+R@x[:3]
    d.mocap_pos[mc]=target_center+delta@(original_pos-center)
    oq=Rotation.from_matrix(delta)*Rotation.from_quat(o['quaternion_wxyz'][frame][[1,2,3,0]])
    d.mocap_quat[mc]=oq.as_quat()[[3,0,1,2]]
    m.opt.gravity[:]=report['diagnostic_gravity']
    for name,value in zip(report['finger_joint_names'],x[3:]):d.qpos[m.joint(name).qposadr[0]]=value
    result=evaluate(m,d,oid)
    # Map the fixed diagnostic hand back while restoring the original object.
    target_position=center+delta.T@(origin-target_center)
    target_rotation=delta.T@R
    witness=report['trials'][a.trial]
    result.update(complete=True,trial=a.trial,controls=checks,
        search_hand_object_penetration_m=witness['max_hand_object_penetration_m'],
        search_hand_self_penetration_m=witness['max_hand_self_penetration_m'],
        original_world_wrist_position=target_position.tolist(),original_world_wrist_rotation=target_rotation.tolist(),
        finger_joint_names=report['finger_joint_names'],finger_qpos=x[3:].tolist(),
        accepted_trajectory=False,motion_modified=False,
        next_required='Inverse kinematics, full scene/body clearance, sequence fitting, image alignment and temporal review',
        input_sha256={**report['input_sha256'],**{str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in (report_path,params_path)}})
    a.destination.mkdir(parents=True,exist_ok=False)
    (a.destination/'enclosure_validation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('contacts','rejected','input_sha256')}),flush=True)


if __name__=='__main__':main()
