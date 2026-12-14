"""Sparse reachability checks along the observed object path, not a trajectory."""
import argparse, hashlib, json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import kin, belongs
from demo_box_separation import stable_contacts
from audit_demo_manifold_grasp import evaluate as manifold


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','grasp','destination'):p.add_argument(key,type=Path)
    a=p.parse_args();receipt=json.loads((a.grasp/'pose_polish.json').read_text());assert receipt['single_pose_checks_pass']
    files=[a.source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz')]+[a.grasp/'pose_polish.json',a.grasp/'polished_pose.npz']
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    m=mujoco.MjModel.from_xml_path(str(files[0]));m.opt.disableflags=0;d=mujoco.MjData(m)
    motion=np.load(files[1])['qpos'];obj=np.load(files[2]);grasp=np.load(files[4])['qpos']
    oid=m.body('demo_object').id;mc=int(m.body_mocapid[oid]);wrist=m.body('right_wrist_yaw_link').id;pelvis=m.body('pelvis').id
    joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(tuple('right_'+s for s in ('shoulder_','elbow_','wrist_'))) and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    fingers=[m.jnt_qposadr[j] for j in range(m.njnt) if m.joint(j).name.startswith('right_hand_') and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    adr=m.jnt_qposadr[joints];lo=np.r_[m.jnt_range[joints,0],-np.pi];hi=np.r_[m.jnt_range[joints,1],np.pi]
    robot={g for g in range(m.ngeom) if belongs(m,int(m.geom_bodyid[g]),pelvis) and m.geom_contype[g]}
    relative=receipt['object_relative_wrist'];local_pos=np.array(relative['position']);local_R=np.array(relative['rotation'])
    previous=np.r_[grasp[adr],0.];rows=[];poses=[]
    frames=sorted(set(range(0,len(motion),10))|{len(motion)-1},reverse=True)
    a.destination.mkdir(parents=True,exist_ok=False)
    for frame in frames:
        fixed=motion[frame].copy();fixed[fingers]=grasp[fingers]
        d.mocap_pos[mc]=obj['position'][frame];d.mocap_quat[mc]=obj['quaternion_wxyz'][frame]
        R=Rotation.from_quat(obj['quaternion_wxyz'][frame][[1,2,3,0]]).as_matrix()
        target_pos=R@local_pos+obj['position'][frame];target_R=R@local_R
        d.qpos[:]=fixed;kin(m,d)
        first,last=[d.geom_xpos[m.geom(f'fitted_bottle_frustum_{i}').id].copy() for i in (0,39)]
        center=(first+last)/2;axis=last-first;axis/=np.linalg.norm(axis)
        def residual(x):
            d.qpos[:]=fixed;d.qpos[adr]=x[:7];kin(m,d)
            orbit=Rotation.from_rotvec(axis*x[7]).as_matrix()
            goal_pos=center+orbit@(target_pos-center);goal_R=orbit@target_R
            return np.r_[(d.xpos[wrist]-goal_pos)*1000,Rotation.from_matrix(goal_R@d.xmat[wrist].reshape(3,3).T).as_rotvec()*200]
        fit=least_squares(residual,np.clip(previous,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=100,xtol=1e-10,ftol=1e-10,gtol=1e-10)
        errors=residual(fit.x);pose=d.qpos.copy()
        pairs=[dict(first=m.geom(int(c.geom1)).name,second=m.geom(int(c.geom2)).name,depth_m=-float(c.dist)) for c in stable_contacts(m,d) if c.dist<0 and (int(c.geom1) in robot or int(c.geom2) in robot)]
        pairs.sort(key=lambda r:-r['depth_m']);support=manifold(m,d,oid)
        row=dict(frame=frame,position_error_m=float(np.linalg.norm(errors[:3])/1000),rotation_error_degrees=float(np.linalg.norm(errors[3:])/200*180/np.pi),
            grasp_axis_rotation_radians=float(fit.x[7]),
            maximum_robot_penetration_m=max([0.]+[p['depth_m'] for p in pairs]),worst_pairs=pairs[:4],gravity_feasible=support['gravity_feasible'])
        rows.append(row);poses.append(pose);previous=fit.x
        (a.destination/'progress.json').write_text(json.dumps(dict(complete=False,rows=rows),indent=2))
        print('TRANSPORT_REACH',json.dumps(row),flush=True)
    for path,h in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    np.savez(a.destination/'independent_poses.npz',qpos=np.array(poses),source_frames=np.array(frames))
    (a.destination/'reachability.json').write_text(json.dumps(dict(complete=True,accepted_trajectory=False,grasp_axis_rotation_enabled=True,rows=rows,input_sha256=hashes,
        limitations=['Sparse independent poses, not motion frames; never play this array as a trajectory.',
                     'Grasp is queried even before observed contact to measure reachability, not to prescribe task timing.',
                     'Root/torso/legs and object follow existing tracks; no transition or collision repair performed.']),indent=2))


if __name__=='__main__':main()
