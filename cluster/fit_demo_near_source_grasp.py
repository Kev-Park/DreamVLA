"""Search supported endpoint arm postures nearest the observed arm.

The validated finger shape may rotate about the bottle axis. Root, torso, legs,
left arm, object and source files are fixed. Saved rows are poses, not motion.
"""
import argparse, hashlib, json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import kin, belongs
from demo_box_separation import stable_contacts
from audit_demo_manifold_grasp import evaluate as manifold


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','grasp','destination'):p.add_argument(key,type=Path)
    a=p.parse_args()
    files=[a.source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz')]+[a.grasp/'polished_pose.npz',a.grasp/'pose_polish.json']
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    receipt=json.loads(files[4].read_text());assert receipt['single_pose_checks_pass']
    frame=int(receipt['source_frame']);source=np.load(files[1])['qpos'][frame];held=np.load(files[3])['qpos'];objects=np.load(files[2])
    m=mujoco.MjModel.from_xml_path(str(files[0]));m.opt.disableflags=0;d=mujoco.MjData(m)
    oid=m.body('demo_object').id;mc=int(m.body_mocapid[oid]);pelvis=m.body('pelvis').id;wrist=m.body('right_wrist_yaw_link').id
    d.mocap_pos[mc]=objects['position'][frame];d.mocap_quat[mc]=objects['quaternion_wxyz'][frame]
    arm=[j for j in range(m.njnt) if m.joint(j).name.startswith(tuple('right_'+s for s in ('shoulder_','elbow_','wrist_'))) and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    fingers=[m.jnt_qposadr[j] for j in range(m.njnt) if m.joint(j).name.startswith('right_hand_') and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    adr=m.jnt_qposadr[arm];assert len(adr)==7
    fixed=source.copy();fixed[fingers]=held[fingers]
    lo=np.r_[m.jnt_range[arm,0],-np.pi];hi=np.r_[m.jnt_range[arm,1],np.pi]
    robot={g for g in range(m.ngeom) if m.geom_contype[g] and belongs(m,int(m.geom_bodyid[g]),pelvis)}
    mutable={g for g in robot if m.body(int(m.geom_bodyid[g])).name.startswith(tuple('right_'+s for s in ('shoulder_','elbow_','wrist_','hand_')))}
    d.qpos[:]=held;kin(m,d);position=d.xpos[wrist].copy();rotation=d.xmat[wrist].reshape(3,3).copy()
    first,last=[d.geom_xpos[m.geom(f'fitted_bottle_frustum_{i}').id].copy() for i in (0,39)]
    center=(first+last)/2;axis=last-first;axis/=np.linalg.norm(axis)
    def state(x):
        d.qpos[:]=fixed;d.qpos[adr]=x[:7];kin(m,d)
        turn=Rotation.from_rotvec(axis*x[7]).as_matrix()
        error=np.r_[(d.xpos[wrist]-(center+turn@(position-center)))*1000,
                    Rotation.from_matrix((turn@rotation)@d.xmat[wrist].reshape(3,3).T).as_rotvec()*200]
        contacts={}
        for c in stable_contacts(m,d):
            pair=tuple(sorted((int(c.geom1),int(c.geom2))))
            if any(g in robot for g in pair):contacts[pair]=min(contacts.get(pair,np.inf),float(c.dist))
        return error,contacts
    seeds=[np.r_[held[adr],0.]]
    for angle in np.linspace(-np.pi,np.pi,9)[:-1]:
        for arm_seed in (source[adr],held[adr]):seeds.append(np.r_[arm_seed,angle])
    a.destination.mkdir(parents=True,exist_ok=False);rows=[];poses=[]
    for trial,seed in enumerate(seeds):
        fit=least_squares(lambda x:np.r_[state(x)[0],(x[:7]-source[adr])*.2],np.clip(seed,lo+1e-7,hi-1e-7),bounds=(lo,hi),max_nfev=120)
        x=fit.x;rounds=[]
        _,contacts=state(x);pairs={pair for pair,gap in contacts.items() if gap<.0001 and any(g in mutable for g in pair)}
        for iteration in range(4):
            active=sorted(pairs)
            def clear(z):
                _,current=state(z)
                return np.array([min(float(mujoco.mj_geomDistance(m,d,g,h,.01,None)),current.get((g,h),np.inf))-.00002 for g,h in active])*1000
            constraints=[dict(type='eq',fun=lambda z:state(z)[0])]
            if active:constraints.append(dict(type='ineq',fun=clear))
            result=minimize(lambda z:float(np.sum((z[:7]-source[adr])**2)),x,method='SLSQP',bounds=list(zip(lo,hi)),constraints=constraints,options=dict(maxiter=120,ftol=1e-10,eps=1e-6))
            x=result.x;error,contacts=state(x);depth=max([0.]+[-v for v in contacts.values()]);newpairs={pair for pair,gap in contacts.items() if gap<.0001 and any(g in mutable for g in pair)}
            rounds.append(dict(solver_success=bool(result.success),message=str(result.message),active_pairs=len(active),max_penetration_m=depth,equality_norm=float(np.linalg.norm(error))))
            if depth<=1e-8 and np.linalg.norm(error)<.01:break
            pairs.update(newpairs)
        error,contacts=state(x);pose=d.qpos.copy();support=manifold(m,d,oid);depth=max([0.]+[-v for v in contacts.values()])
        row=dict(trial=trial,source_frame=frame,arm_distance_rad=float(np.linalg.norm(x[:7]-source[adr])),orbit_rad=float(x[7]),position_error_m=float(np.linalg.norm(error[:3])/1000),rotation_error_rad=float(np.linalg.norm(error[3:])/200),max_penetration_m=depth,gravity_feasible=support['gravity_feasible'],rounds=rounds)
        row['single_pose_pass']=bool(depth<=1e-8 and np.linalg.norm(error)<.01 and support['gravity_feasible'])
        rows.append(row);poses.append(pose)
        (a.destination/'progress.json').write_text(json.dumps(dict(complete=False,rows=rows),indent=2));print('NEAR_SOURCE_GRASP',json.dumps({k:v for k,v in row.items() if k!='rounds'}),flush=True)
    for path,h in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    np.savez(a.destination/'arm_pose_candidates.npz',qpos=np.array(poses),source_frame=frame)
    passed=[r for r in rows if r['single_pose_pass']];best=min(passed,key=lambda r:r['arm_distance_rad']) if passed else None
    if best:np.savez(a.destination/'best_pose.npz',qpos=poses[best['trial']],source_frame=frame)
    (a.destination/'grasp_search.json').write_text(json.dumps(dict(complete=True,accepted_trajectory=False,rows=rows,selected_trial=None if best is None else best['trial'],baseline_arm_distance_rad=float(np.linalg.norm(held[adr]-source[adr])),input_sha256=hashes,
        limitations=['Independent endpoint poses, not a trajectory','Source-scene collision checks; detailed-room audit still required','Near-contact static support, not loaded dynamics']),indent=2))


if __name__=='__main__':main()
