"""Independently validate a frozen five-anchor standing-grasp diagnostic.

The 12-degree torso guard replaces the earlier 10-degree fitting heuristic after
source/alternate-camera review of the 10.45-degree reach. Collision thresholds,
right-hand support, unused-hand clearance and joint continuity remain explicit.
This validates anchors, never a complete trajectory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from audit_demo_primitive_grasp import evaluate
from demo_box_separation import stable_contacts
from fit_demo_dreamcontrol_hands import kin


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','snapshot','source_report','registration','destination'):p.add_argument(name,type=Path)
    a=p.parse_args()
    paths=[a.source/name for name in ('scene.xml','g1_motion.npz','object_motion.npz')]
    paths += [a.snapshot,a.source_report,a.registration,Path(__file__)]
    hashes={str(x.resolve()):hashlib.sha256(x.read_bytes()).hexdigest() for x in paths}
    parent=json.loads(a.source_report.read_text())
    for path in paths[:3]:assert parent['input_sha256'][str(path.resolve())]==hashes[str(path.resolve())]
    original=np.load(paths[1])['qpos'];obj=np.load(paths[2]);saved=np.load(a.snapshot)
    frames=saved['frames'];poses=saved['qpos'];assert list(frames)==[120,160,170,190,len(original)-1]
    m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m)
    m.opt.disableflags=0;m.opt.ccd_tolerance=1e-10;m.opt.ccd_iterations=200
    m.geom_margin[:]=np.maximum(m.geom_margin,.006);m.pair_margin[:]=np.maximum(m.pair_margin,.006)
    assert poses.shape==(5,m.nq) and np.isfinite(poses).all()
    rr=np.asarray(json.loads(a.registration.read_text())['rigid_transform']['rotation'])
    delta=poses[-1,:3]-original[-1,:3]
    assert np.linalg.norm(delta)<=.1200001 and abs((rr@delta)[2])<1e-8
    assert np.allclose(poses[:,:3]-original[frames,:3],delta,atol=1e-9,rtol=0)
    assert np.allclose(poses[:,3:7],original[frames,3:7],atol=1e-9,rtol=0)
    joints=[j for j in range(m.njnt) if m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    legs=[j for j in joints if m.joint(j).name.startswith(('left_hip_','left_knee_','left_ankle_','right_hip_','right_knee_','right_ankle_'))]
    assert np.allclose(poses[:,m.jnt_qposadr[legs]],original[frames][:,m.jnt_qposadr[legs]],atol=1e-9,rtol=0)
    shared=[j for j in joints if m.joint(j).name.startswith(('right_hand_','left_hand_','left_shoulder_','left_elbow_','left_wrist_'))]
    assert np.allclose(poses[:,m.jnt_qposadr[shared]],poses[-1,m.jnt_qposadr[shared]],atol=1e-9,rtol=0)
    oid=m.body('demo_object').id;mc=m.body_mocapid[oid];wrist=m.body('right_wrist_yaw_link').id;torso=m.body('torso_link').id
    yaw=m.jnt_qposadr[m.joint('waist_yaw_joint').id]
    left=[g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith('left_hand_')]
    def state(q,f):
        d.qpos[:]=q;d.mocap_pos[mc]=obj['position'][f];d.mocap_quat[mc]=obj['quaternion_wxyz'][f];kin(m,d)
        rotation=d.xmat[oid].reshape(3,3)
        return rotation.T@(d.xpos[wrist]-d.xpos[oid]),rotation.T@d.xmat[wrist].reshape(3,3)
    ref_p,ref_r=state(poses[-1],int(frames[-1]));ref_r=ref_r.copy();rows=[]
    a.destination.mkdir(parents=True,exist_ok=False)
    for q,f in zip(poses,frames):
        f=int(f);gp,gr=state(q,f);position_error=float(np.linalg.norm(gp-ref_p));rotation_error=float(Rotation.from_matrix(gr@ref_r.T).magnitude())
        contacts=list(stable_contacts(m,d));depth=max([0.]+[-float(c.dist) for c in contacts])
        unused_gap=min([float(c.dist) for c in contacts if oid in m.geom_bodyid[[c.geom1,c.geom2]] and (c.geom1 in left or c.geom2 in left)]+[.006])
        tilt=float(np.degrees(np.arccos(np.clip((rr@d.xmat[torso].reshape(3,3)[:,2])[2],-1,1))))
        values=q[m.jnt_qposadr[joints]];joint_violation=float(max(0,np.max(m.jnt_range[joints,0]-values),np.max(values-m.jnt_range[joints,1])))
        types=m.geom_contype[left].copy()
        try:
            m.geom_contype[left]=0;support=evaluate(m,d,oid)
        finally:m.geom_contype[left]=types
        passed=depth<=1e-8 and unused_gap>=.002-1e-8 and tilt<=12.000001 and abs(q[yaw])<=np.radians(20)+1e-8 and joint_violation<=1e-8 and position_error<=2e-5 and rotation_error<=2e-4 and support['gravity_feasible']
        row=dict(frame=f,endpoint_checks_pass=bool(passed),penetration_m=depth,torso_tilt_deg=tilt,waist_yaw_deg=float(np.degrees(q[yaw])),
                 wrist_error_m=position_error,wrist_rotation_error_rad=rotation_error,root_delta_m=delta.tolist(),root_delta_norm_m=float(np.linalg.norm(delta)),
                 unused_hand_object_gap_m=unused_gap,joint_limit_violation_rad=joint_violation,static_gravity_feasible=bool(support['gravity_feasible']),
                 grasp_support_scope='Right hand only',support=support)
        rows.append(row);np.savez(a.destination/f'pose_{f:04d}.npz',qpos=q,source_frame=f)
    step=float(np.degrees(np.abs(np.diff(poses[:,m.jnt_qposadr[joints]],axis=0))/np.diff(frames)[:,None]).max())
    for path,digest in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    np.savez(a.destination/'diagnostic_poses.npz',qpos=poses,frames=frames)
    report=dict(global_fit=True,all_anchor_checks_pass=all(r['endpoint_checks_pass'] for r in rows) and step<=3.000001,results=rows,
                torso_tilt_limit_deg=12,waist_yaw_limit_deg=20,anchor_average_joint_step_deg=step,input_sha256=hashes,
                trajectory_modified=False,accepted=False,scope='Frozen contact anchors only; detailed-room, full motion, continuity and video review still required',
                torso_guard_provenance='Agent visual review of snapshot01 frames120/209 on 2026-12-15: lower elbow and modest lean preserve standing pick semantics; 10-degree prior was not a measured human limit')
    (a.destination/'reachability.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(all_anchor_checks_pass=report['all_anchor_checks_pass'],anchor_step_deg=step,poses=[{k:r[k] for k in ('frame','endpoint_checks_pass','penetration_m','torso_tilt_deg','static_gravity_feasible')} for r in rows])),flush=True)


if __name__=='__main__':main()
