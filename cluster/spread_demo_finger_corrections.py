"""Extend audited pair corrections smoothly into adjacent frames, then re-audit."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    a=p.parse_args();source=a.source.resolve()
    paths=[source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz','motion_adaptation_receipt.json')]
    receipt=json.loads(paths[-1].read_text())
    parents=[Path(k) for k in receipt['input_sha256'] if Path(k).name=='g1_motion.npz']
    if len(parents)!=1:raise ValueError('Expected one verified parent motion')
    parent=parents[0];paths.append(parent)
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if hashes[str(parent)]!=receipt['input_sha256'][str(parent)]:raise ValueError('Parent changed')
    if hashes[str(paths[1])]!=receipt['output_motion_sha256']:raise ValueError('Candidate changed')
    m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m)
    values=dict(np.load(paths[1]));q=values['qpos'];base=np.load(parent)['qpos']
    joints=[m.joint(name).id for name in receipt['changed_joint_names']]
    if any(not m.joint(j).name.startswith('right_hand_') for j in joints):raise ValueError('Hand-only source required')
    qa=m.jnt_qposadr[joints];delta=q[:,qa]-base[:,qa];spread=np.zeros_like(delta)
    active=[]
    for fit in receipt['fits']:
        if not fit['applied']:continue
        f=fit['frame'];active.extend([f,f+1])
        if f<4 or f+5>=len(q):raise ValueError('Insufficient taper context')
        for k in range(f-4,f+6):
            if k<=f:
                t=(k-(f-4))/4.;weight=t*t*(3-2*t);spread[k]+=weight*delta[f]
            else:
                t=((f+5)-k)/4.;weight=t*t*(3-2*t);spread[k]+=weight*delta[f+1]
    if not np.allclose(spread[active],delta[active],atol=1e-12):raise ValueError('Overlapping tapers changed corrected anchors')
    proposed=q.copy();proposed[:,qa]=base[:,qa]+spread
    if np.any(proposed[:,qa]<m.jnt_range[joints,0]-1e-9) or np.any(proposed[:,qa]>m.jnt_range[joints,1]+1e-9):
        raise ValueError('Taper exceeds physical joint limits')
    body=[];objects=np.load(paths[2]);mc=int(m.body_mocapid[m.body('demo_object').id])
    for f,pose in enumerate(proposed):
        d.qpos[:]=pose;d.mocap_pos[mc]=objects['position'][f];d.mocap_quat[mc]=objects['quaternion_wxyz'][f]
        mujoco.mj_kinematics(m,d);body.append(d.xpos.copy())
    values.update(qpos=proposed,joint_positions=proposed[:,7:],body_positions=np.asarray(body))
    if any(hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[str(p)] for p in paths):raise ValueError('Inputs changed')
    a.destination.mkdir(parents=True,exist_ok=False)
    for name in ('scene.xml','object_motion.npz','human_parameters.npz','scene_parameters.json','retarget_receipt.json','hand_model.json','manual_path_edits.json','environment','bottle_parameters.json'):
        if (source/name).exists():(a.destination/name).symlink_to((source/name).resolve(),target_is_directory=(source/name).is_dir())
    np.savez(a.destination/'g1_motion.npz',**values)
    report=dict(candidate_only=True,accepted=False,input_sha256=hashes,
                output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
                changed_joint_names=receipt['changed_joint_names'],root_arms_object_track_unchanged=True,
                method='Four-frame smoothstep taper of pair corrections into adjacent frames; corrected anchors unchanged; physical limits checked',
                max_hand_step_deg=float(np.rad2deg(abs(np.diff(proposed[:,qa],axis=0))).max()),
                limitations=['Requires full interpolated collision audit and comparison video; no dynamics or semantic certification.'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(report,indent=2))
    print('TAPER_COMPLETE',report['max_hand_step_deg'],flush=True)


if __name__=='__main__':main()
