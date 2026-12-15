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
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from fit_demo_dreamcontrol_hands import kin
from demo_box_separation import stable_contacts
from audit_demo_primitive_grasp import evaluate, controls


def bottle_frame(m, d):
    candidate=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'v4_geom_106')
    if candidate >= 0 and m.geom_type[candidate] == mujoco.mjtGeom.mjGEOM_CYLINDER and m.geom_contype[candidate]:
        g=m.geom('v4_geom_106').id
        return d.geom_xpos[g].copy(),d.geom_xmat[g].reshape(3,3).copy()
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
    paths += [a.donor_grasp/'pose_polish.json',a.donor_grasp/'polished_pose.npz',a.donor/'bottle_parameters.json']
    hashes={str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    for name in ('scene.xml','g1_motion.npz','object_motion.npz'):
        f=(a.donor/name).resolve()
        assert report['input_sha256'][str(f)]==hashes[str(f)]
    m=mujoco.MjModel.from_xml_path(str(a.source/'scene.xml'));m.opt.disableflags=0;m.opt.ccd_tolerance=1e-10;m.opt.ccd_iterations=200;d=mujoco.MjData(m)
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
    old_shape=json.loads((a.donor/'bottle_parameters.json').read_text())
    target_geom=m.geom('v4_geom_106').id
    assert m.geom_type[target_geom]==mujoco.mjtGeom.mjGEOM_CYLINDER
    radius,halfheight=m.geom_size[target_geom,:2]
    scale=np.diag([1.,1.,2*halfheight/old_shape['height']])
    contact_targets=[]
    # One material point per rigid finger body avoids demanding that a rigid
    # contact patch itself stretch with the bottle radius.
    for contact in {c['robot_body']:c for c in donor_support['contacts']}.values():
        body=donor.body(contact['robot_body']).id
        object_point=np.asarray(contact['point']);normal=np.asarray(contact['normal'])
        robot_point=object_point-normal*contact['gap_m']
        local=dd.xmat[body].reshape(3,3).T@(robot_point-dd.xpos[body])
        surface=scale@(basis.T@(object_point-center))
        radial=np.linalg.norm(surface[:2]);assert radial>1e-4
        surface[:2]*=radius/radial
        assert abs(surface[2])<halfheight-.005,'Donor contact does not lie on cylinder sidewall'
        # Inward normal on the target cylinder; all mapped contacts lie on sidewall.
        transformed_normal=-np.r_[surface[:2]/radius,0.]
        local_normal=dd.xmat[body].reshape(3,3).T@normal
        contact_targets.append((contact['robot_body'],local,surface-transformed_normal*.00002,local_normal,transformed_normal))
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
    for angle in (-3*np.pi/4, 3*np.pi/4):
        turn=Rotation.from_euler('z',angle).as_matrix()
        position=target_center+target_basis@turn@relative_position
        rotation=target_basis@turn@relative_rotation
        def residual(x):
            d.qpos[:]=seed;d.qpos[qa]=x;kin(m,d)
            contact_errors=[];normal_errors=[]
            for name,local,target,local_normal,normal in contact_targets:
                body=m.body(name).id
                point=d.xpos[body]+d.xmat[body].reshape(3,3)@local
                desired=target_center+target_basis@turn@target
                contact_errors.extend((point-desired)*10000)
                normal_errors.extend((d.xmat[body].reshape(3,3)@local_normal-target_basis@turn@normal)*100)
            depths={g:0. for g in mutable}
            for c in stable_contacts(m,d):
                for g in (int(c.geom1),int(c.geom2)):
                    if g in depths:depths[g]=max(depths[g],.00002-float(c.dist))
            return np.r_[contact_errors,normal_errors,np.array(list(depths.values()))*10000,(d.xpos[wrist]-position)*10,
                         Rotation.from_matrix(d.xmat[wrist].reshape(3,3)@rotation.T).as_rotvec()*100,
                         (x-seed[qa])*.01]
        mutable=[g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith(('right_shoulder_','right_elbow_','right_wrist_','right_hand_')) and (m.geom_contype[g] or m.geom_conaffinity[g])]
        def wrist_ik(x):
            d.qpos[:]=seed;d.qpos[m.jnt_qposadr[arm]]=x;kin(m,d)
            return np.r_[(d.xpos[wrist]-position)*1000,Rotation.from_matrix(d.xmat[wrist].reshape(3,3)@rotation.T).as_rotvec()*100]
        initial=least_squares(wrist_ik,seed[m.jnt_qposadr[arm]],bounds=(m.jnt_range[arm,0],m.jnt_range[arm,1]),max_nfev=180)
        start=seed[qa].copy();start[:7]=initial.x
        lower=np.maximum(m.jnt_range[editable,0],start-.35);upper=np.minimum(m.jnt_range[editable,1],start+.35)
        fit=least_squares(residual,np.clip(start,lower+1e-8,upper-1e-8),bounds=(lower,upper),jac='3-point',diff_step=1e-4,max_nfev=300,ftol=1e-9,gtol=1e-9,xtol=1e-9)
        error=residual(fit.x);pose=d.qpos.copy()
        depth=max([0.]+[-float(c.dist) for c in stable_contacts(m,d)])
        support=evaluate(m,d,oid)
        row=dict(orbit_rad=float(angle),maximum_contact_target_error_m=float(np.max(np.linalg.norm(error[:3*len(contact_targets)].reshape(-1,3),axis=1))/10000),max_source_penetration_m=depth,gravity_feasible=support['gravity_feasible'],contacts=support['contacts'],solver_success=bool(fit.success))
        rows.append(row);poses.append(pose)
        (a.destination/'progress.json').write_text(json.dumps(rows,indent=2))
        print(json.dumps({k:v for k,v in row.items() if k!='contacts'}),flush=True)
    for path,digest in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    np.savez(a.destination/'diagnostic_poses.npz',qpos=np.array(poses),source_frame=a.frame)
    (a.destination/'cross_clip_grasp.json').write_text(json.dumps(dict(complete=True,trajectory_modified=False,accepted=False,source_frame=a.frame,contact_target_scale=scale.tolist(),target_cylinder_radius_m=float(radius),target_cylinder_halfheight_m=float(halfheight),contact_targets_count=len(contact_targets),input_sha256=hashes,controls=controls(),trials=rows,limitations=['Isolated endpoint poses only, no temporal or full-room certification.','Axisymmetric grasp-orbit hypothesis; target geometry unchanged, no scaling.','Named finger surface points mapped radially to fixed cylindrical sidewall; native exterior contact and force support independently checked.']),indent=2))


if __name__=='__main__':
    main()
