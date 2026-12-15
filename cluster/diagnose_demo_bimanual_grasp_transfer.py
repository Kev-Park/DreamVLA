"""Transfer a checked bimanual grip between corresponding parametric crate rails.

Produces an isolated pose diagnostic, not an accepted motion trajectory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from audit_demo_manifold_grasp import evaluate,controls
from fit_demo_dreamcontrol_hands import kin
from demo_box_separation import stable_contacts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','target','destination'):p.add_argument(name,type=Path)
    p.add_argument('--source-frame',type=int,required=True);p.add_argument('--target-frame',type=int,required=True);a=p.parse_args()
    paths=[folder/name for folder in [a.source,a.target] for name in ['scene.xml','g1_motion.npz','object_motion.npz']]
    hashes={str(x.resolve()):hashlib.sha256(x.read_bytes()).hexdigest() for x in paths}
    models=[];datas=[];poses=[]
    for folder,frame in [(a.source,a.source_frame),(a.target,a.target_frame)]:
        m=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'));m.opt.disableflags=0;m.opt.ccd_tolerance=1e-10;m.opt.ccd_iterations=200
        m.geom_margin[:]=np.maximum(m.geom_margin,.001);d=mujoco.MjData(m);q=np.load(folder/'g1_motion.npz')['qpos'][frame].copy();o=np.load(folder/'object_motion.npz');oid=m.body('demo_object').id;mc=m.body_mocapid[oid]
        d.qpos[:]=q;d.mocap_pos[mc]=o['position'][frame];d.mocap_quat[mc]=o['quaternion_wxyz'][frame];kin(m,d)
        models.append(m);datas.append(d);poses.append(q)
    source_check=evaluate(models[0],datas[0],models[0].body('demo_object').id)
    if not source_check['gravity_feasible']:raise ValueError('Donor grip failed independent source check')
    m,d=models[1],datas[1];q=poses[1].copy();oid=m.body('demo_object').id;object_R=d.xmat[oid].reshape(3,3).copy();object_p=d.xpos[oid].copy();rows=[]
    for side,rail_name,brace_name in [('left','v4_geom_119','v4_geom_124'),('right','v4_geom_109','v4_geom_112')]:
        rails=[model.geom(rail_name).id for model in models];braces=[model.geom(brace_name).id for model in models]
        for model,rail,brace in zip(models,rails,braces):
            assert model.geom_type[rail]==model.geom_type[brace]==mujoco.mjtGeom.mjGEOM_BOX
        for ids,axes in [(rails,[0,2]),(braces,[0,1])]:
            np.testing.assert_allclose(models[0].geom_size[ids[0],axes],models[1].geom_size[ids[1],axes],atol=1e-12,rtol=0)
            np.testing.assert_allclose(models[0].geom_quat[ids[0]],models[1].geom_quat[ids[1]],atol=1e-12,rtol=0)
        delta=models[1].geom_pos[rails[1]]-models[0].geom_pos[rails[0]];delta=delta.copy();delta[1]=models[1].geom_pos[braces[1],1]-models[0].geom_pos[braces[0],1]
        donor_m,donor_d=models[0],datas[0];donor_oid=donor_m.body('demo_object').id;donor_w=donor_m.body(side+'_wrist_yaw_link').id;donor_R=donor_d.xmat[donor_oid].reshape(3,3)
        target_p=object_p+object_R@(donor_R.T@(donor_d.xpos[donor_w]-donor_d.xpos[donor_oid])+delta)
        target_R=object_R@donor_R.T@donor_d.xmat[donor_w].reshape(3,3)
        for j in range(m.njnt):
            name=m.joint(j).name
            if name.startswith(side+'_hand_'):q[m.jnt_qposadr[j]]=poses[0][donor_m.jnt_qposadr[donor_m.joint(name).id]]
        joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(side+'_') and any(s in m.joint(j).name for s in ['shoulder','elbow','wrist'])]
        adr=m.jnt_qposadr[joints];w=m.body(side+'_wrist_yaw_link').id;seed=q[adr].copy()
        def residual(x):
            d.qpos[:]=q;d.qpos[adr]=x;kin(m,d)
            return np.r_[100*(d.xpos[w]-target_p),10*Rotation.from_matrix(d.xmat[w].reshape(3,3)@target_R.T).as_rotvec(),.001*(x-seed)]
        fit=least_squares(residual,np.clip(seed,m.jnt_range[joints,0]+1e-8,m.jnt_range[joints,1]-1e-8),bounds=(m.jnt_range[joints,0],m.jnt_range[joints,1]),max_nfev=300,ftol=1e-12,xtol=1e-12,gtol=1e-12)
        q[adr]=fit.x;errors=residual(fit.x)
        rows.append(dict(side=side,rail_translation_delta_m=delta.tolist(),wrist_position_error_m=float(np.linalg.norm(errors[:3])/100),wrist_rotation_error_rad=float(np.linalg.norm(errors[3:6])/10),solver_success=bool(fit.success)))
    d.qpos[:]=q;kin(m,d);contacts=[dict(first=m.geom(c.geom1).name,second=m.geom(c.geom2).name,depth_m=-float(c.dist)) for c in stable_contacts(m,d) if c.dist<0]
    check=evaluate(m,d,oid)
    for path,h in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    a.destination.mkdir(parents=True,exist_ok=False)
    np.savez(a.destination/'transferred_pose.npz',qpos=q,source_frame=a.target_frame)
    report=dict(complete=True,accepted_trajectory=False,single_pose_only=True,source_frame=a.source_frame,target_frame=a.target_frame,input_sha256=hashes,controls=controls(),donor_support=source_check,target_support=check,arms=rows,maximum_source_penetration_m=max([0]+[c['depth_m'] for c in contacts]),worst_contacts=sorted(contacts,key=lambda c:-c['depth_m'])[:12],limitations=['Matching rail cross-sections do not prove a valid full-body pose or trajectory.','Detailed-room clearance and visual review are still required.'])
    (a.destination/'grasp_transfer.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(arms=rows,gravity_feasible=check['gravity_feasible'],maximum_source_penetration_m=report['maximum_source_penetration_m'])),flush=True)


if __name__=='__main__':main()
