"""Single-pose arm fitting with bottle-axis grasp rotation; root/object stay fixed."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from audit_demo_manifold_grasp import evaluate as manifold
from demo_box_separation import stable_contacts
from fit_demo_dreamcontrol_hands import kin, belongs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','target','destination'):p.add_argument(key,type=Path)
    p.add_argument('--frame',type=int,required=True)
    a=p.parse_args();target=json.loads(a.target.read_text());assert target['complete'] and target['gravity_feasible']
    paths=[a.source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz')]+[a.target]
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    for path,h in target['input_sha256'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    m=mujoco.MjModel.from_xml_path(str(paths[0]));m.opt.disableflags=0;d=mujoco.MjData(m)
    seed=np.load(paths[1])['qpos'][a.frame].copy();objects=np.load(paths[2]);oid=m.body('demo_object').id;mc=int(m.body_mocapid[oid])
    d.mocap_pos[mc]=objects['position'][a.frame];d.mocap_quat[mc]=objects['quaternion_wxyz'][a.frame]
    fixed=seed.copy()
    for name,value in zip(target['finger_joint_names'],target['finger_qpos']):fixed[m.joint(name).qposadr[0]]=value
    joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(tuple('right_'+s for s in ('shoulder_','elbow_','wrist_'))) and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    assert len(joints)==7
    adr=m.jnt_qposadr[joints];lo=np.r_[m.jnt_range[joints,0],-np.pi];hi=np.r_[m.jnt_range[joints,1],np.pi]
    wrist=m.body('right_wrist_yaw_link').id;pelvis=m.body('pelvis').id
    robot=[g for g in range(m.ngeom) if belongs(m,int(m.geom_bodyid[g]),pelvis) and m.geom_contype[g]]
    desired_pos=np.array(target['original_world_wrist_position']);desired_R=np.array(target['original_world_wrist_rotation'])
    d.qpos[:]=seed;kin(m,d)
    first,last=[d.geom_xpos[m.geom(f'fitted_bottle_frustum_{i}').id].copy() for i in (0,39)]
    object_center=(first+last)/2;axis=last-first;axis/=np.linalg.norm(axis)
    def state(x):
        d.qpos[:]=fixed;d.qpos[adr]=x[:7];kin(m,d)
        orbit=Rotation.from_rotvec(axis*x[7]).as_matrix()
        goal_pos=object_center+orbit@(desired_pos-object_center)
        goal_R=orbit@desired_R
        pos=d.xpos[wrist]-goal_pos
        rot=Rotation.from_matrix(goal_R@d.xmat[wrist].reshape(3,3).T).as_rotvec()
        depths={g:0. for g in robot};pairs=[]
        for c in stable_contacts(m,d):
            if float(c.dist)<0 and (int(c.geom1) in depths or int(c.geom2) in depths):
                pairs.append(dict(geom1=m.geom(int(c.geom1)).name,geom2=m.geom(int(c.geom2)).name,depth_m=-float(c.dist)))
                for g in (int(c.geom1),int(c.geom2)):
                    if g in depths:depths[g]=max(depths[g],-float(c.dist))
        return pos,rot,np.array(list(depths.values())),pairs
    def residual(x,clearance):
        pos,rot,depths,_=state(x)
        return np.r_[pos*1000,rot*200,depths*2000 if clearance else []]
    starts=[np.r_[seed[adr],0.]]
    rng=np.random.default_rng(20261214)
    starts.extend(np.clip(np.r_[seed[adr]+rng.normal(0,.3,7),angle],lo+1e-6,hi-1e-6) for angle in np.linspace(-np.pi,np.pi,8)[:-1])
    a.destination.mkdir(parents=True,exist_ok=False);rows=[];poses=[]
    for index,start in enumerate(starts):
        fit=least_squares(lambda x:residual(x,False),np.clip(start,lo+1e-6,hi-1e-6),bounds=(lo,hi),max_nfev=200,xtol=1e-11,ftol=1e-11,gtol=1e-11)
        pos,rot,depths,_=state(fit.x)
        initial_ik=dict(position_error_m=float(np.linalg.norm(pos)),rotation_error_degrees=float(np.linalg.norm(rot)*180/np.pi),maximum_collision_depth_m=float(depths.max(initial=0)))
        if depths.max(initial=0)>1e-6:
            fit=least_squares(lambda x:residual(x,True),fit.x,bounds=(lo,hi),max_nfev=200,diff_step=1e-4,xtol=1e-10,ftol=1e-10,gtol=1e-10)
        pos,rot,depths,pairs=state(fit.x);pose=d.qpos.copy();check=manifold(m,d,oid)
        row=dict(trial=index,solver_success=bool(fit.success),position_error_m=float(np.linalg.norm(pos)),rotation_error_degrees=float(np.linalg.norm(rot)*180/np.pi),
            grasp_rotation_about_bottle_radians=float(fit.x[7]),initial_ik=initial_ik,
            maximum_robot_collision_depth_m=float(depths.max(initial=0)),worst_pairs=sorted(pairs,key=lambda p:-p['depth_m'])[:10],
            gravity_feasible=check['gravity_feasible'],contacts=check['contacts'],rejected_contacts=check['rejected'],
            joint_positions=dict(zip([m.joint(j).name for j in joints],map(float,fit.x[:7]))))
        assert np.array_equal(pose[:7],seed[:7])
        rows.append(row);poses.append(pose)
        (a.destination/'progress.json').write_text(json.dumps(dict(complete=False,rows=rows),indent=2))
        print('ARM_GRASP',index,row['position_error_m'],row['rotation_error_degrees'],row['maximum_robot_collision_depth_m'],row['gravity_feasible'],flush=True)
    for path,h in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    np.savez(a.destination/'arm_pose_candidates.npz',qpos=np.array(poses),source_frame=a.frame)
    (a.destination/'arm_fit.json').write_text(json.dumps(dict(complete=True,accepted=False,frame=a.frame,rows=rows,input_sha256=hashes,
        root_unchanged=True,object_unchanged=True,source_motion_unchanged=True,
        grasp_axis_rotation_enabled=True,grasp_axis=axis.tolist(),grasp_center=object_center.tolist(),
        limitations=['Single-pose candidates, not a trajectory or continuity test.',
                     'Collisions cover the source scene; the detailed room needs a separate registered audit.',
                     'Native static support is not a loaded dynamic grasp.']),indent=2))


if __name__=='__main__':main()
