"""Compose verified motion-only candidates and fit a constant left-arm offset."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('hands','legs','destination'):p.add_argument(name,type=Path)
    a=p.parse_args();source=a.hands.resolve();legs=a.legs.resolve()
    paths=[source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz','motion_adaptation_receipt.json')]
    paths += [legs/n for n in ('scene.xml','g1_motion.npz','object_motion.npz','motion_adaptation_receipt.json')]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    for name in ('scene.xml','object_motion.npz'):
        if hashes[str(source/name)]!=hashes[str(legs/name)]:raise ValueError('Candidate scene/object mismatch')
    receipts=[json.loads((folder/'motion_adaptation_receipt.json').read_text()) for folder in (source,legs)]
    for folder,receipt in zip((source,legs),receipts):
        if receipt['output_motion_sha256']!=hashes[str(folder/'g1_motion.npz')]:raise ValueError('Candidate hash mismatch')
    m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m)
    values=dict(np.load(source/'g1_motion.npz'));q=values['qpos'].copy();legq=np.load(legs/'g1_motion.npz')['qpos']
    if q.shape!=legq.shape or not np.array_equal(q[:,:7],legq[:,:7]):raise ValueError('Root/timing mismatch')
    legnames=receipts[1]['changed_joint_names']
    if any(not name.startswith(tuple(side+'_'+part for side in ('left','right') for part in ('hip_','knee_','ankle_'))) for name in legnames):
        raise ValueError('Expected leg-only source')
    legqa=[m.jnt_qposadr[m.joint(name).id] for name in legnames]
    expected_differences=legqa+[m.jnt_qposadr[j] for j in range(m.njnt) if m.joint(j).name.startswith('right_hand_')]
    unchanged=np.ones(m.nq,dtype=bool);unchanged[expected_differences]=False
    if not np.array_equal(q[:,unchanged],legq[:,unchanged]):raise ValueError('Unrelated motion differences between candidates')
    q[:,legqa]=legq[:,legqa]
    names=['left_shoulder_pitch_joint','left_shoulder_roll_joint','left_elbow_joint']
    joints=[m.joint(name).id for name in names];qa=m.jnt_qposadr[joints]
    hand=[g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith('left_hand_') and m.geom_contype[g]]
    obstacle=[g for g in range(m.ngeom) if m.geom_contype[g] and
              (m.body(int(m.geom_bodyid[g])).name.startswith(tuple(side+'_'+part for side in ('left','right') for part in ('hip_','knee_','ankle_')))
               or m.body(int(m.geom_bodyid[g])).name in ('pelvis','torso_link'))]
    pairs=[(g,h) for g in hand for h in obstacle]
    if not pairs:raise ValueError('Missing clearance geometry')
    lo=np.maximum(-.2,np.max(m.jnt_range[joints,0]-q[:,qa],axis=0))
    hi=np.minimum(.2,np.min(m.jnt_range[joints,1]-q[:,qa],axis=0))
    if np.any(lo>=hi):raise ValueError('No constant offset feasible')
    def residual(x):
        gaps=[]
        for pose in q:
            d.qpos[:]=pose;d.qpos[qa]+=x;mujoco.mj_kinematics(m,d)
            gaps.extend(max(.0002-mujoco.mj_geomDistance(m,d,g,h,.03,None),0.)*1000 for g,h in pairs)
        return np.r_[gaps,max(gaps)*np.sqrt(len(gaps)),x*2]
    def jacobian(x):
        columns=[]
        for j in range(len(x)):
            left=x.copy();right=x.copy();left[j]=max(lo[j],x[j]-.001);right[j]=min(hi[j],x[j]+.001)
            columns.append((residual(right)-residual(left))/(right[j]-left[j]))
        return np.column_stack(columns)
    fit=least_squares(residual,np.clip(np.zeros(3),lo+.01*(hi-lo),hi-.01*(hi-lo)),
                      jac=jacobian,bounds=(lo,hi),max_nfev=60,ftol=1e-8,xtol=1e-8,gtol=1e-8)
    q[:,qa]+=fit.x;body=[];objects=np.load(source/'object_motion.npz');mc=int(m.body_mocapid[m.body('demo_object').id])
    for f,pose in enumerate(q):
        d.qpos[:]=pose;d.mocap_pos[mc]=objects['position'][f];d.mocap_quat[mc]=objects['quaternion_wxyz'][f]
        mujoco.mj_kinematics(m,d);body.append(d.xpos.copy())
    values.update(qpos=q,joint_positions=q[:,7:],body_positions=np.asarray(body))
    if any(hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[str(p)] for p in paths):raise ValueError('Input changed')
    a.destination.mkdir(parents=True,exist_ok=False)
    for name in ('scene.xml','object_motion.npz','human_parameters.npz','scene_parameters.json','retarget_receipt.json','hand_model.json','manual_path_edits.json','environment','bottle_parameters.json'):
        if (source/name).exists():(a.destination/name).symlink_to((source/name).resolve(),target_is_directory=(source/name).is_dir())
    np.savez(a.destination/'g1_motion.npz',**values)
    report=dict(candidate_only=True,accepted=False,input_sha256=hashes,
                output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
                changed_joint_names=legnames+names,constant_left_arm_offset_rad=dict(zip(names,fit.x.tolist())),
                solver_success=bool(fit.success),evaluations=fit.nfev,
                root_right_arm_hand_joints_object_track_unchanged=True,
                objective='Compose leg-only source and hand source; constant left shoulder/elbow offsets <=0.2rad within physical limits; all native-frame hand/leg/torso 200um clearance hinge*1000, max weighted sqrt(samples), offsets*2.',
                limitations=['Full dense self/object/environment audit and detailed-room audit required.',
                             'Constant offsets preserve joint increments but can alter hand path; source alignment and three-view comparison required.',
                             'No dynamics, force closure or semantic certification.'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(report,indent=2))
    print('COMPOSE_COMPLETE',report['constant_left_arm_offset_rad'],flush=True)


if __name__=='__main__':main()
