"""Jointly fit a connected arm approach between observed and supported poses.

No per-frame IK branch selection. Root/body/object tracks remain fixed. The
endpoint and source wrist path guide the fit; no hand-orientation target is
imposed in the interior. Dense independent collision audits remain mandatory.
"""
import argparse, hashlib, json, time
from pathlib import Path
import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from fit_demo_dreamcontrol_hands import kin, belongs
from demo_box_separation import stable_contacts
from audit_demo_manifold_grasp import evaluate as manifold
from demo_fit_room_proxies import build as build_room, penalties as room_penalties


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','parent','initial','room_glb','registration','destination'):p.add_argument(key,type=Path)
    p.add_argument('--end-frame',type=int,required=True)
    p.add_argument('--contact-audits',nargs='+',type=Path,
                   help='Independent collision reports identifying intervals needing extra control points')
    a=p.parse_args();end=a.end_frame
    paths=[a.source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz')]+[a.parent/'g1_motion.npz',a.parent/'motion_adaptation_receipt.json',a.initial/'g1_motion.npz',a.room_glb,a.registration]
    paths+=a.contact_audits or []
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    m=mujoco.MjModel.from_xml_path(str(paths[0]));m.opt.disableflags=0;d=mujoco.MjData(m)
    original=np.load(paths[1])['qpos'];values=dict(np.load(paths[3]));parent=values['qpos'];objects=np.load(paths[2])
    initial=np.load(paths[5])['qpos']
    assert 8<end<len(parent)-1 and original.shape==parent.shape==initial.shape
    assert hashlib.sha256((a.parent/'scene.xml').read_bytes()).hexdigest()==hashlib.sha256(paths[0].read_bytes()).hexdigest()
    prefixes=tuple('right_'+s for s in ('shoulder_','elbow_','wrist_'))
    joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(prefixes) and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    fingers=[j for j in range(m.njnt) if m.joint(j).name.startswith('right_hand_') and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    arm_adr=m.jnt_qposadr[joints];fa=m.jnt_qposadr[fingers];assert len(arm_adr)==7
    adr=np.r_[arm_adr,fa]
    wrist=m.body('right_wrist_yaw_link').id;pelvis=m.body('pelvis').id;oid=m.body('demo_object').id;mc=int(m.body_mocapid[oid])
    robot={g for g in range(m.ngeom) if m.geom_contype[g] and belongs(m,int(m.geom_bodyid[g]),pelvis)}
    mutable=sorted(g for g in robot if m.body(int(m.geom_bodyid[g])).name.startswith(prefixes+('right_hand_',)))
    m,room=build_room(paths[0],a.room_glb,a.registration,original[:end+1],[m.geom(g).name for g in mutable]);d=mujoco.MjData(m)
    robot={room['original_geom_ids'][g] for g in robot};mutable=[room['original_geom_ids'][g] for g in mutable]
    def set_frame(frame,q):
        d.qpos[:]=q;d.mocap_pos[mc]=objects['position'][frame];d.mocap_quat[mc]=objects['quaternion_wxyz'][frame];kin(m,d)
    set_frame(end,parent[end]);check=manifold(m,d,oid)
    assert check['gravity_feasible'],'Endpoint must have independent static support'
    set_frame(end,parent[end]);assert max([0.]+[-float(c.dist) for c in stable_contacts(m,d) if int(c.geom1) in robot or int(c.geom2) in robot])<=1e-8
    assert max(room_penalties(m,d,mutable,room,margin=0.).values())<=1e-7,'Endpoint intersects detailed room'
    endpoint_wrist=d.xpos[wrist].copy();source_wrist=[]
    for f in range(end+1):set_frame(f,original[f]);source_wrist.append(d.xpos[wrist].copy())
    source_wrist=np.array(source_wrist);t=np.arange(end+1)/end;smooth=t*t*(3-2*t)
    guide=source_wrist+smooth[:,None]*(endpoint_wrist-source_wrist[-1])
    weights=np.array([r['proximity_weight'] for r in json.loads(paths[4].read_text())['frame_fits']])
    assert weights[end]>.999
    fixed=original[:end+1].copy()
    fixed[:,fa]=(1-weights[:end+1,None])*original[:end+1,fa]+weights[:end+1,None]*parent[end,fa]
    fixed[0,fa]=original[0,fa];fixed[-1,fa]=parent[end,fa]
    contact_frames=[]
    for audit_path in a.contact_audits or []:
        audit=json.loads(audit_path.read_text())
        assert audit['samples']>len(original), 'Require subframe collision evidence'
        for pair in audit['worst_pairs'].values():
            if pair['depth_m']>.0001:
                frame=float(pair['frame'])+float(pair.get('fraction',0.))
                if 0<frame<end:contact_frames.append(frame)
    added_knots=sorted({f for frame in contact_frames for f in range(int(np.floor(frame))-1,int(np.ceil(frame))+2) if 0<f<end})
    knots=np.unique(np.r_[np.linspace(0,end,8),end-4,end-2,added_knots]);start=original[0,adr];finish=parent[end,adr]
    controls=np.column_stack([np.interp(knots,np.arange(len(initial)),initial[:,j]) for j in adr])
    lo=np.tile(m.jnt_range[joints+fingers,0],len(knots)-2);hi=np.tile(m.jnt_range[joints+fingers,1],len(knots)-2)
    samples=[];velocity=np.zeros(m.nv)
    for f in range(end+1):
        for fraction in ([0.,.25,.5,.75] if f<end else [0.]):
            pose=fixed[f].copy();position=objects['position'][f].copy();quat=objects['quaternion_wxyz'][f].copy();target=guide[f].copy()
            if fraction:
                mujoco.mj_differentiatePos(m,velocity,1.,fixed[f],fixed[f+1]);mujoco.mj_integratePos(m,pose,velocity,fraction)
                position=(1-fraction)*position+fraction*objects['position'][f+1]
                other=objects['quaternion_wxyz'][f+1];other=other if quat@other>=0 else -other;quat=(1-fraction)*quat+fraction*other;quat/=np.linalg.norm(quat)
                target=(1-fraction)*target+fraction*guide[f+1]
            samples.append((f,fraction,pose,position,quat,target))
    a.destination.mkdir(parents=True,exist_ok=False);calls=0;started=time.time()
    def curve(x):return PchipInterpolator(knots,np.vstack([start,x.reshape(-1,len(adr)),finish]),axis=0)(np.arange(end+1))
    def residual(x):
        nonlocal calls
        q=curve(x);parts=[];worst=0.;wrist_error=0.
        for f,fraction,pose,position,quat,target in samples:
            d.qpos[:]=pose;d.qpos[adr]=q[f] if not fraction else (1-fraction)*q[f]+fraction*q[f+1]
            d.mocap_pos[mc]=position;d.mocap_quat[mc]=quat;kin(m,d)
            error=d.xpos[wrist]-target;wrist_error=max(wrist_error,float(np.linalg.norm(error)))
            depths={g:0. for g in mutable}
            for c in stable_contacts(m,d):
                for g in (int(c.geom1),int(c.geom2)):
                    if g in depths:depths[g]=max(depths[g],.00002-float(c.dist));worst=max(worst,-float(c.dist))
            for g,value in room_penalties(m,d,mutable,room).items():
                depths[g]=max(depths[g],value);worst=max(worst,value-.00002)
            parts.extend([error*300,np.array(list(depths.values()))*10000])
        parts.extend([np.diff(q,axis=0).ravel()*2,np.diff(q,n=2,axis=0).ravel()*20,(q-original[:end+1,adr]).ravel()*.2,(q[:,7:]-fixed[:,fa]).ravel()*3])
        calls+=1
        if calls%100==0:
            progress=dict(complete=False,residual_calls=calls,elapsed_seconds=time.time()-started,max_sample_penetration_m=worst,max_wrist_guide_error_m=wrist_error)
            (a.destination/'progress.json').write_text(json.dumps(progress,indent=2));print('APPROACH',json.dumps(progress),flush=True)
        return np.concatenate(parts)
    def jacobian(x):
        base=residual(x);matrix=np.empty((len(base),len(x)))
        for j in range(len(x)):
            step=.0001 if x[j]+.0001<=hi[j] else -.0001
            assert lo[j]<=x[j]+step<=hi[j]
            shifted=x.copy();shifted[j]+=step;matrix[:,j]=(residual(shifted)-base)/step
        return matrix
    result=least_squares(residual,controls[1:-1].ravel(),jac=jacobian,bounds=(lo,hi),max_nfev=80,ftol=1e-6)
    proposed=parent.copy();proposed[:end+1]=fixed;proposed[:end+1,adr]=curve(result.x)
    assert np.array_equal(proposed[0],original[0]);assert np.allclose(proposed[end],parent[end],atol=1e-12)
    changed=adr;unchanged=np.ones(m.nq,bool);unchanged[changed]=False
    assert np.array_equal(proposed[:,unchanged],parent[:,unchanged])
    for path,h in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    for name in ('scene.xml','object_motion.npz','human_parameters.npz','scene_parameters.json','retarget_receipt.json','hand_model.json','manual_path_edits.json','environment','bottle_parameters.json'):
        path=a.parent/name
        if path.exists():(a.destination/name).symlink_to(path.resolve(),target_is_directory=path.is_dir())
    values.update(qpos=proposed,root_translation=proposed[:,:3],root_quaternion_wxyz=proposed[:,3:7],joint_positions=proposed[:,7:]);values.pop('body_positions',None)
    np.savez(a.destination/'g1_motion.npz',**values)
    receipt=dict(candidate_only=True,accepted=False,input_sha256=hashes,output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
        changed_joint_names=[m.joint(j).name for j in joints+fingers],root_object_left_arm_legs_torso_unchanged=True,frame_range=[0,end],endpoint_static_support=True,
        initialization='Connected shape-preserving cubic arm/finger path from preceding candidate',objective='Wrist position guide, soft source-proximity finger prior, collision clearance, joint velocity/acceleration regularization; fixed endpoints',
        fitting_samples=len(samples),solver_success=bool(result.success),solver_message=str(result.message),residual_calls=calls,elapsed_seconds=time.time()-started,
        control_knots=knots.tolist(),audit_contact_frames=sorted(set(contact_frames)),added_contact_knots=added_knots,
        jacobian_absolute_step_rad=.0001,room_proxy_coverage=room['coverage'],room_reach_bounds=room['source_bounds'],
        max_joint_step_rad=float(abs(np.diff(proposed[:,changed],axis=0)).max()),pending=['Independent dense collisions','Detailed-room clearance','Three-frame source/alternate comparisons','Loaded grasp/semantic assessment'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(receipt,indent=2));print('COMPLETE',json.dumps(receipt),flush=True)


if __name__=='__main__':main()
