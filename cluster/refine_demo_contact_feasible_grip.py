"""Check exact transport of an independently verified grip at one target frame.

Keeps the root/legs and object fixed; changes the waist, working arm
and fingers. Diagnostic only, with independent source collision/support checks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import kin, belongs
from demo_box_separation import stable_contacts
from audit_demo_primitive_grasp import evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','grasp','independent','registration','seed_pose','destination'):p.add_argument(key,type=Path)
    p.add_argument('--frame',type=int,required=True);p.add_argument('--grip-orbit-deg',type=float,required=True);p.add_argument('--root-advance-m',type=float,required=True);a=p.parse_args()
    paths=[a.source/name for name in ('scene.xml','g1_motion.npz','object_motion.npz')]
    paths += [a.grasp/'pose_polish.json',a.grasp/'polished_pose.npz',a.independent/'manifold_grasp.json']
    paths += [a.registration,a.seed_pose,Path(__file__)]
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
    relative=dict(report['object_relative_wrist'])
    bottle=[g for g in range(m.ngeom) if m.geom(g).name.startswith('fitted_bottle_frustum_')]
    assert len(bottle)>8
    centers=m.geom_pos[bottle].copy();center=centers.mean(axis=0)
    _,singular,vectors=np.linalg.svd(centers-center,full_matrices=False)
    assert singular[1]/singular[0]<.01
    axis=vectors[0];orbit=Rotation.from_rotvec(axis*np.radians(a.grip_orbit_deg)).as_matrix()
    relative['position']=center+orbit@(np.asarray(relative['position'])-center)
    relative['rotation']=orbit@np.asarray(relative['rotation'])
    target=d.xpos[oid]+rotation@np.asarray(relative['position'])
    orientation=rotation@np.asarray(relative['rotation']);wrist=m.body('right_wrist_yaw_link').id
    arm=[j for j in range(m.njnt) if m.joint(j).name.startswith(('waist_','right_shoulder_','right_elbow_','right_wrist_','left_shoulder_','left_elbow_','left_wrist_')) and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    fingers=[j for j in range(m.njnt) if m.joint(j).name.startswith('right_hand_') and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    assert len(arm)==17 and len(fingers)==7
    registration=json.loads(a.registration.read_text())
    for path in paths[:3]:
        recorded={str(Path(k).resolve()):v for k,v in registration['input_sha256'].items()}
        assert recorded[str(path.resolve())]==hashes[str(path.resolve())]
    room_rotation=np.asarray(registration['rigid_transform']['rotation']);torso=m.body('torso_link').id
    up=room_rotation.T@np.array([0.,0.,1.])
    initial_root=np.load(paths[1])['qpos'][0,:3]
    direction=obj['position'][0]-initial_root;direction-=up*(direction@up);direction/=np.linalg.norm(direction)
    assert 0<=a.root_advance_m<=.15
    root_displacement=direction*a.root_advance_m
    seed[:3]+=root_displacement
    def vertical():
        return room_rotation@d.xmat[torso].reshape(3,3)[:,2]
    seed[m.jnt_qposadr[fingers]]=grip[m.jnt_qposadr[fingers]];adr=m.jnt_qposadr[arm]
    warm=np.load(a.seed_pose);assert int(warm['source_frame'])==a.frame
    assert np.allclose(warm['qpos'][:7],seed[:7],atol=1e-9,rtol=0)
    seed[adr]=warm['qpos'][adr]
    def residual(x):
        d.qpos[:]=seed;d.qpos[adr]=x;kin(m,d)
        return np.r_[(d.xpos[wrist]-target)*1000,Rotation.from_matrix(d.xmat[wrist].reshape(3,3)@orientation.T).as_rotvec()*100]
    initial=least_squares(residual,np.clip(seed[adr],m.jnt_range[arm,0]+1e-8,m.jnt_range[arm,1]-1e-8),bounds=(m.jnt_range[arm,0],m.jnt_range[arm,1]),max_nfev=300,ftol=1e-12,xtol=1e-12,gtol=1e-12)
    m.geom_margin[:]=np.maximum(m.geom_margin,.002);m.pair_margin[:]=np.maximum(m.pair_margin,.002)
    def contact_gaps(x):
        residual(x);pairs={}
        for c in stable_contacts(m,d):
            pair=tuple(sorted((int(c.geom1),int(c.geom2))))
            pairs[pair]=min(pairs.get(pair,float('inf')),float(c.dist))
        return pairs
    mutable_bodies={int(m.jnt_bodyid[j]) for j in arm}
    def controllable(pair):
        return any(belongs(m,int(m.geom_bodyid[g]),body) for g in pair for body in mutable_bodies)
    all_initial=contact_gaps(initial.x)
    immutable={pair:gap for pair,gap in all_initial.items() if not controllable(pair)}
    if any(gap < -1e-8 for gap in immutable.values()):
        raise ValueError('Fixed geometry already penetrates; arm-only solve cannot repair it')
    x=initial.x;known={pair for pair in all_initial if controllable(pair)};rounds=[]
    for iteration in range(5):
        ordered=sorted(known)
        def clearance(x):
            current=contact_gaps(x)
            return np.array([current.get(pair,.002)-(0. if oid in m.geom_bodyid[list(pair)] else .00002) for pair in ordered])*1000
        def objective(x):
            residual(x)
            return .5*float((x-seed[adr])@(x-seed[adr]))+10*(1-vertical()[2])
        result=minimize(objective,x,method='SLSQP',bounds=list(map(tuple,m.jnt_range[arm])),constraints=[dict(type='eq',fun=residual),dict(type='ineq',fun=clearance),dict(type='ineq',fun=lambda x:(residual(x),vertical()[2]-np.cos(np.radians(10.)))[1])],options=dict(maxiter=160,ftol=1e-12,eps=1e-6))
        x=result.x;error=residual(x);current=contact_gaps(x);depth=max([0.]+[-v for v in current.values()])
        check=evaluate(m,d,oid)
        row=dict(torso_tilt_deg=float(np.degrees(np.arccos(np.clip(vertical()[2],-1,1)))),iteration=iteration,solver_success=bool(result.success),message=str(result.message),wrist_position_error_m=float(np.linalg.norm(error[:3])/1000),wrist_orientation_error_rad=float(np.linalg.norm(error[3:6])/100),source_maximum_penetration_m=depth,static_gravity_feasible=check['gravity_feasible'])
        rounds.append(row);print(json.dumps(row),flush=True)
        if depth<=1e-8 and check['gravity_feasible'] and row['wrist_position_error_m']<1e-5 and row['wrist_orientation_error_rad']<1e-4 and row['torso_tilt_deg']<=10.:break
        known.update(pair for pair in current if controllable(pair))
    error=residual(result.x);pose=d.qpos.copy();depth=max([0.]+[-float(c.dist) for c in stable_contacts(m,d)])
    support=evaluate(m,d,oid)
    for path,digest in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    a.destination.mkdir(parents=True,exist_ok=False)
    np.savez(a.destination/'exact_grip_pose.npz',qpos=pose,source_frame=a.frame)
    result=dict(optimization_contacts="Only pairs influenced by editable upper-body joints; fixed contacts independently checked and preserved. Hand/object gap >=0; other mutable pairs >=20um.",immutable_initial_pairs=[dict(geoms=[m.geom(g).name for g in pair],gap_m=gap) for pair,gap in immutable.items()],root_displacement_m=root_displacement.tolist(),constant_placement_direction_from_frame0=True,grip_orbit_degrees=a.grip_orbit_deg,bottle_axis_mocap=axis.tolist(),bottle_axis_point_mocap=center.tolist(),torso_tilt_deg=float(np.degrees(np.arccos(np.clip(vertical()[2],-1,1)))),complete=True,trajectory_modified=False,accepted_trajectory=False,frame=a.frame,input_sha256=hashes,
                wrist_position_error_m=float(np.linalg.norm(error[:3])/1000),wrist_orientation_error_rad=float(np.linalg.norm(error[3:6])/100),
                source_maximum_penetration_m=depth,static_gravity_feasible=support['gravity_feasible'],support=support,
                rounds=rounds,editable_joints=[m.joint(j).name for j in arm+fingers],code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),limitations=['Single pose only; no temporal or full-room clearance certification.'])
    (a.destination/'exact_grip_pose.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ['frame','wrist_position_error_m','wrist_orientation_error_rad','source_maximum_penetration_m','static_gravity_feasible']}))


if __name__=='__main__':main()
