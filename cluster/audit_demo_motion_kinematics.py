"""Time-based robot continuity and hand/object geometry; no semantic acceptance."""
import argparse,hashlib,json
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
    paths=[a.source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz')]
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m)
    motion=np.load(paths[1]);objects=np.load(paths[2]);q=motion['qpos'];fps=float(motion['fps']);assert fps>0 and len(q)>2
    assert len(q)==len(objects['position']) and q.shape[1]==m.nq and np.isfinite(q).all()
    vel=np.empty((len(q)-1,m.nv))
    for f in range(len(q)-1):mujoco.mj_differentiatePos(m,vel[f],1/fps,q[f],q[f+1])
    accel=np.diff(vel,axis=0)*fps;hinges=[]
    for j in range(m.njnt):
        if m.jnt_type[j]!=mujoco.mjtJoint.mjJNT_HINGE:continue
        adr=int(m.jnt_qposadr[j]);v=int(m.jnt_dofadr[j]);fv=int(np.argmax(abs(vel[:,v])));fa=int(np.argmax(abs(accel[:,v])))
        hinges.append(dict(joint=m.joint(j).name,max_step_rad=float(abs(vel[:,v]).max()/fps),
            max_velocity_rad_s=float(abs(vel[:,v]).max()),velocity_interval=[fv,fv+1],
            max_acceleration_rad_s2=float(abs(accel[:,v]).max()),acceleration_frames=[fa,fa+1,fa+2],
            limit_violation_rad=float(max(0,m.jnt_range[j,0]-q[:,adr].min(),q[:,adr].max()-m.jnt_range[j,1])) if m.jnt_limited[j] else None))
    names=('left_ankle_roll_link','right_ankle_roll_link','right_wrist_yaw_link');body={n:m.body(n).id for n in names}
    oid=m.body('demo_object').id;mc=int(m.body_mocapid[oid]);og=np.flatnonzero((m.geom_bodyid==oid)&(m.geom_contype!=0))
    hg=[g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith('right_hand_') and m.geom_contype[g]]
    rows=[];relative=[];body_positions={n:[] for n in names}
    for f,pose in enumerate(q):
        d.qpos[:]=pose;d.mocap_pos[mc]=objects['position'][f];d.mocap_quat[mc]=objects['quaternion_wxyz'][f];mujoco.mj_kinematics(m,d)
        for n,b in body.items():body_positions[n].append(d.xpos[b].copy())
        ro=d.xmat[oid].reshape(3,3);rw=d.xmat[body['right_wrist_yaw_link']].reshape(3,3)
        rp=ro.T@(d.xpos[body['right_wrist_yaw_link']]-d.xpos[oid]);rr=ro.T@rw;relative.append((rp,rr))
        gap=None;pair=None
        for g in hg:
            for h in og:
                if np.linalg.norm(d.geom_xpos[g]-d.geom_xpos[h])>m.geom_rbound[g]+m.geom_rbound[h]+.05:continue
                distance=float(mujoco.mj_geomDistance(m,d,g,int(h),.05,None))
                if distance<.05 and (gap is None or distance<gap):gap=distance;pair=[m.geom(g).name,m.geom(int(h)).name]
        rows.append(dict(frame=f,time_s=f/fps,right_hand_object_gap_m=gap,gap_pair=pair,
            right_wrist_object_relative_position_m=rp.tolist(),right_wrist_object_relative_rotation=rr.tolist(),
            feet_world_m={n:body_positions[n][-1].tolist() for n in names[:2]}))
    body_steps={}
    for n,values in body_positions.items():
        delta=np.linalg.norm(np.diff(values,axis=0),axis=1);f=int(np.argmax(delta));body_steps[n]=dict(max_step_m=float(delta[f]),max_speed_m_s=float(delta[f]*fps),interval=[f,f+1])
    rp_step=np.linalg.norm(np.diff(np.array([r[0] for r in relative]),axis=0),axis=1)
    rr_step=np.array([Rotation.from_matrix(relative[f+1][1]@relative[f][1].T).magnitude() for f in range(len(q)-1)])
    report=dict(complete=True,frames=len(q),fps=fps,full_sequence=True,input_sha256=hashes,
        root_max_translation_step_m=float(np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1).max()),
        root_max_linear_speed_m_s=float(np.linalg.norm(vel[:,:3],axis=1).max()),
        root_max_angular_speed_rad_s=float(np.linalg.norm(vel[:,3:6],axis=1).max()),
        joints=sorted(hinges,key=lambda r:-r['max_step_rad']),body_motion=body_steps,
        hand_object_relative_max_translation_step_m=float(rp_step.max()),
        hand_object_relative_max_rotation_step_rad=float(rr_step.max()),
        intended_foot_support_annotation_available=False,
        limitations=['Velocities/accelerations use recorded fps; no motor/torque feasibility claim.',
          'Foot motion is reported throughout; intended stance is unannotated. Pair with room foot-clearance report.',
          'Hand-object distance uses existing collision shapes at recorded frames; null means no pair within50mm.',
          'Wrist/object relative motion is not a grasp-success measure; interaction timing needs source/user review.'])
    for path,h in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    a.destination.mkdir(parents=True,exist_ok=False)
    (a.destination/'motion_continuity.json').write_text(json.dumps(report,indent=2));(a.destination/'frame_geometry.json').write_text(json.dumps(rows))
    print(json.dumps(dict(complete=True,frames=len(q),fps=fps,worst_joint=report['joints'][0])),flush=True)


if __name__=='__main__':main()
