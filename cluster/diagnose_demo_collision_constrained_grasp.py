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
from scipy.optimize import least_squares, minimize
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
    paths += [a.donor_grasp/'pose_polish.json',a.donor_grasp/'polished_pose.npz',a.source/'bottle_parameters.json',a.donor/'bottle_parameters.json']
    hashes={str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    for name in ('scene.xml','g1_motion.npz','object_motion.npz'):
        f=(a.donor/name).resolve()
        assert report['input_sha256'][str(f)]==hashes[str(f)]
    m=mujoco.MjModel.from_xml_path(str(a.source/'scene.xml'));m.opt.disableflags=0;m.geom_margin[:]=np.maximum(m.geom_margin,.001);m.pair_margin[:]=np.maximum(m.pair_margin,.001);d=mujoco.MjData(m)
    donor=mujoco.MjModel.from_xml_path(str(a.donor/'scene.xml'));donor.opt.disableflags=0;dd=mujoco.MjData(donor)
    objects=np.load(a.source/'object_motion.npz');donor_objects=np.load(a.donor/'object_motion.npz')
    oid=m.body('demo_object').id;mc=int(m.body_mocapid[oid]);dm=int(donor.body_mocapid[donor.body('demo_object').id])
    seed=np.load(a.source/'g1_motion.npz')['qpos'][a.frame].copy()
    held=np.load(a.donor_grasp/'polished_pose.npz')['qpos']
    dd.qpos[:]=held;dd.mocap_pos[dm]=donor_objects['position'][report['source_frame']];dd.mocap_quat[dm]=donor_objects['quaternion_wxyz'][report['source_frame']];kin(donor,dd)
    center,basis=bottle_frame(donor,dd);dw=donor.body('right_wrist_yaw_link').id
    relative_position=basis.T@(dd.xpos[dw]-center);relative_rotation=basis.T@dd.xmat[dw].reshape(3,3)
    donor_support=evaluate(donor,dd,donor.body('demo_object').id)
    assert donor_support['gravity_feasible']
    old_shape=json.loads((a.donor/'bottle_parameters.json').read_text());new_shape=json.loads((a.source/'bottle_parameters.json').read_text())
    radial_ratios=np.array([r['radius_fraction'] for r in new_shape['profile']])*new_shape['height']/(np.array([r['radius_fraction'] for r in old_shape['profile']])*old_shape['height'])
    assert np.ptp(radial_ratios)<1e-6,'Bottle profiles are not corresponding affine shapes'
    scale=np.diag([float(np.mean(radial_ratios))]*2+[new_shape['height']/old_shape['height']])
    contact_targets=[]
    # One material point per rigid finger body avoids demanding that a rigid
    # contact patch itself stretch with the bottle radius.
    for contact in {c['robot_body']:c for c in donor_support['contacts']}.values():
        body=donor.body(contact['robot_body']).id
        object_point=np.asarray(contact['point']);normal=np.asarray(contact['normal'])
        robot_point=object_point-normal*contact['gap_m']
        local=dd.xmat[body].reshape(3,3).T@(robot_point-dd.xpos[body])
        surface=scale@(basis.T@(object_point-center))
        transformed_normal=np.linalg.solve(scale.T,basis.T@normal);transformed_normal/=np.linalg.norm(transformed_normal)
        contact_targets.append((contact['robot_body'],local,surface-transformed_normal*.00002))
    d.qpos[:]=seed;d.mocap_pos[mc]=objects['position'][a.frame];d.mocap_quat[mc]=objects['quaternion_wxyz'][a.frame];kin(m,d)
    target_center,target_basis=bottle_frame(m,d)
    fingers=[j for j in range(m.njnt) if m.joint(j).name.startswith('right_hand_') and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    arm=[j for j in range(m.njnt) if m.joint(j).name.startswith(('right_shoulder_','right_elbow_','right_wrist_')) and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    assert len(fingers)==7 and len(arm)==7
    for j in fingers:
        other=donor.joint(m.joint(j).name).id
        seed[m.jnt_qposadr[j]]=held[donor.jnt_qposadr[other]]
    editable=arm+fingers
    qa=m.jnt_qposadr[editable];wrist=m.body('right_wrist_yaw_link').id
    a.destination.mkdir(parents=True,exist_ok=False)
    rows=[];poses=[]
    for angle in np.linspace(-np.pi,np.pi,9)[:-1]:
        turn=Rotation.from_euler('z',angle).as_matrix()
        position=target_center+target_basis@turn@relative_position
        rotation=target_basis@turn@relative_rotation
        def residual(x):
            d.qpos[:]=seed;d.qpos[qa]=x;kin(m,d)
            contact_errors=[]
            for name,local,target in contact_targets:
                body=m.body(name).id
                point=d.xpos[body]+d.xmat[body].reshape(3,3)@local
                desired=target_center+target_basis@turn@target
                contact_errors.extend((point-desired)*10000)
            return np.r_[contact_errors,(d.xpos[wrist]-position)*2,
                         Rotation.from_matrix(d.xmat[wrist].reshape(3,3)@rotation.T).as_rotvec()*2,
                         (x-seed[qa])*.001]
        fit=least_squares(residual,np.clip(seed[qa],m.jnt_range[editable,0]+1e-8,m.jnt_range[editable,1]-1e-8),bounds=(m.jnt_range[editable,0],m.jnt_range[editable,1]),max_nfev=300)
        x=fit.x.copy();error=residual(x);polish=[]
        mutable={g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith(('right_shoulder_','right_elbow_','right_wrist_','right_hand_'))}
        if np.max(np.linalg.norm(error[:3*len(contact_targets)].reshape(-1,3),axis=1))/10000<.001:
            active=set()
            for iteration in range(6):
                residual(x)
                active.update(tuple(sorted((int(c.geom1),int(c.geom2)))) for c in stable_contacts(m,d) if c.dist<.0005 and (int(c.geom1) in mutable or int(c.geom2) in mutable))
                pairs=sorted(active)
                def clear(z):
                    residual(z)
                    distances={}
                    for c in stable_contacts(m,d):
                        key=tuple(sorted((int(c.geom1),int(c.geom2))))
                        distances[key]=min(distances.get(key,.001),float(c.dist))
                    return np.array([distances.get(pair,.001)-.00002 for pair in pairs])*1000
                result=minimize(lambda z:float(residual(z)@residual(z))/1e4,x,method='SLSQP',bounds=list(zip(m.jnt_range[editable,0],m.jnt_range[editable,1])),constraints=[dict(type='ineq',fun=clear)] if pairs else [],options=dict(maxiter=120,ftol=1e-10,eps=1e-6))
                x=result.x;error=residual(x)
                depth_now=max([0.]+[-float(c.dist) for c in stable_contacts(m,d)])
                polish.append(dict(iteration=iteration,solver_success=bool(result.success),message=str(result.message),active_pairs=len(pairs),max_penetration_m=depth_now))
                if depth_now<=1e-8:break
        error=residual(x);pose=d.qpos.copy()
        depth=max([0.]+[-float(c.dist) for c in stable_contacts(m,d)])
        support=evaluate(m,d,oid)
        row=dict(polish=polish,orbit_rad=float(angle),maximum_contact_target_error_m=float(np.max(np.linalg.norm(error[:3*len(contact_targets)].reshape(-1,3),axis=1))/10000),max_source_penetration_m=depth,gravity_feasible=support['gravity_feasible'],contacts=support['contacts'],solver_success=bool(fit.success))
        rows.append(row);poses.append(pose)
        (a.destination/'progress.json').write_text(json.dumps(rows,indent=2))
        print(json.dumps({k:v for k,v in row.items() if k!='contacts'}),flush=True)
    for path,digest in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    np.savez(a.destination/'diagnostic_poses.npz',qpos=np.array(poses),source_frame=a.frame)
    (a.destination/'cross_clip_grasp.json').write_text(json.dumps(dict(complete=True,trajectory_modified=False,accepted=False,source_frame=a.frame,contact_target_scale=scale.tolist(),contact_targets_count=len(contact_targets),input_sha256=hashes,controls=controls(),trials=rows,limitations=['Isolated endpoint poses only, no temporal or full-room certification.','Axisymmetric grasp-orbit hypothesis; target geometry unchanged, no scaling.','Named finger surface points refitted to scaled corresponding bottle surfaces; geometry unchanged; native support independently checked.']),indent=2))


if __name__=='__main__':
    main()
