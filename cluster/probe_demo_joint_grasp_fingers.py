"""Fit contact anchors with bounded, non-regressing feasibility steps.

Standing bottle-pick diagnostic. Shared placement/grasp parameters cannot vary
between anchors. Image arm directions guide embodiment adaptation continuously;
there are no labelled motion phases. This is not a full trajectory certificate.
"""
import argparse
import faulthandler
faulthandler.enable()
import hashlib
import json
import time
import shlex
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation
from audit_demo_primitive_grasp import evaluate as grasp_check
from demo_box_separation import stable_contacts, box_separation
from demo_source_landmark_objective import SourceLandmarks
from fit_demo_dreamcontrol_hands import kin


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','prior','alignment','registration','anchor','seed_probe','placement','checkpoint','destination'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    paths=[a.source/name for name in ('scene.xml','g1_motion.npz','object_motion.npz')]
    paths += [a.alignment,a.registration,a.anchor/'exact_grip_pose.npz',a.seed_probe/'reachability.json',
              a.seed_probe/'diagnostic_poses.npz',a.placement/'selected_pose.json',Path(__file__)]
    paths += [a.checkpoint,a.checkpoint.parent.parent/'retirement.json']
    hashes={str(x.resolve()):hashlib.sha256(x.read_bytes()).hexdigest() for x in paths}
    seed_report=json.loads(paths[6].read_text());placement=json.loads(paths[8].read_text())
    for path in paths[:3]:assert seed_report['input_sha256'][str(path.resolve())]==hashes[str(path.resolve())]
    m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m)
    m.opt.disableflags=0;m.opt.ccd_tolerance=1e-10;m.opt.ccd_iterations=200
    m.geom_margin[:]=np.maximum(m.geom_margin,.002);m.pair_margin[:]=np.maximum(m.pair_margin,.002)
    q=np.load(paths[1])['qpos'];obj=np.load(paths[2]);saved=np.load(paths[5]);aq=saved['qpos'];af=int(saved['source_frame'])
    frames=[120,160,170,190,len(q)-1];assert len(set(frames))==5
    rr=np.asarray(json.loads(a.registration.read_text())['rigid_transform']['rotation']);plane=rr.T[:,:2]
    oid=m.body('demo_object').id;mc=m.body_mocapid[oid];wrist=m.body('right_wrist_yaw_link').id;torso=m.body('torso_link').id
    joints=[j for j in range(m.njnt) if m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE and m.joint(j).name.startswith(('waist_','right_shoulder_','right_elbow_','right_wrist_'))]
    fingers=[j for j in range(m.njnt) if m.joint(j).name.startswith('right_hand_')]
    idle=[j for j in range(m.njnt) if m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE and m.joint(j).name.startswith(('left_shoulder_','left_elbow_','left_wrist_'))]
    assert len(idle)==7
    idle_adr=m.jnt_qposadr[idle]
    idle_seed=np.zeros(7)
    idle_seed[idle.index(m.joint('left_shoulder_roll_joint').id)]=.15
    idle_seed[idle.index(m.joint('left_elbow_joint').id)]=.1
    adr=m.jnt_qposadr[joints];fa=m.jnt_qposadr[fingers];assert len(joints)==10
    yaw=joints.index(m.joint('waist_yaw_joint').id)
    d.qpos[:]=aq;d.mocap_pos[mc]=obj['position'][af];d.mocap_quat[mc]=obj['quaternion_wxyz'][af];kin(m,d)
    base_p=d.xmat[oid].reshape(3,3).T@(d.xpos[wrist]-d.xpos[oid]);base_r=d.xmat[oid].reshape(3,3).T@d.xmat[wrist].reshape(3,3)
    bottle=[g for g in range(m.ngeom) if m.geom(g).name.startswith('fitted_bottle_frustum_')]
    centers=m.geom_pos[bottle];center=centers.mean(axis=0);_,singular,vectors=np.linalg.svd(centers-center,full_matrices=False)
    assert singular[1]/singular[0]<.01;axis=vectors[0]
    landmarks=SourceLandmarks(m,a.alignment,a.prior,len(q));hashes.update(landmarks.input_sha256);landmarks.weight=.01
    mapping=list(json.loads(a.alignment.read_text())['mapping'].values())
    names=[side+'_'+part for side in ('right','left') for part in ('shoulder_pitch_link','elbow_link','wrist_yaw_link')]
    indices=[mapping.index(name) for name in names];bodies=[m.body(name).id for name in names]
    seed_poses=np.load(paths[7])['qpos'];seed_arms=[]
    for f in frames:
        options=[(max(r['penetration_m']*1000,(r['torso_tilt_deg']-10)*10,r['wrist_error_m']*1000,r['wrist_rotation_error_rad']*100),i) for i,r in enumerate(seed_report['results']) if r['frame']==f]
        _,i=min(options);seed_arms.append(seed_poses[i,adr])
    lower_arm=m.jnt_range[joints,0].copy();upper_arm=m.jnt_range[joints,1].copy()
    lower_arm[yaw]=-np.radians(20);upper_arm[yaw]=np.radians(20)
    lower=np.r_[[-.12,-.12,-np.pi,-.03],m.jnt_range[idle,0],np.maximum(-np.radians(3),m.jnt_range[fingers,0]-aq[fa]),np.tile(lower_arm,len(frames))]
    upper=np.r_[[.12,.12,np.pi,.03],m.jnt_range[idle,1],np.minimum(np.radians(3),m.jnt_range[fingers,1]-aq[fa]),np.tile(upper_arm,len(frames))]
    retired=json.loads((a.checkpoint.parent.parent/'retirement.json').read_text())
    assert retired.get('process_released') or retired.get('already_terminal')
    expected=[str(getattr(a,k).resolve()) for k in ('source','prior','alignment','registration','anchor','seed_probe','placement')]
    assert shlex.split(retired['command'])[-8:-1]==expected
    resumed=np.load(a.checkpoint);assert np.array_equal(resumed['frames'],frames)
    old=resumed['parameters'];assert old.shape==(61,)
    seed=np.r_[old[:11],np.zeros(7),old[11:]]
    seed=np.clip(seed,lower+1e-9,upper-1e-9)
    # Expanded collision detection supplies smooth near-contact finger cues;
    # geometry and the final no-penetration criterion remain unchanged.
    m.geom_margin[bottle]=.006
    a.destination.mkdir(parents=True,exist_ok=False);started=time.monotonic()

    def inspect(x,k):
        f=frames[k];arm=x[18+10*k:18+10*(k+1)]
        d.qpos[:]=q[f];d.qpos[:3]+=plane@x[:2];d.qpos[adr]=arm;d.qpos[fa]=aq[fa]+x[11:18];d.qpos[idle_adr]=x[4:11]
        d.mocap_pos[mc]=obj['position'][f];d.mocap_quat[mc]=obj['quaternion_wxyz'][f];kin(m,d)
        turn=Rotation.from_rotvec(axis*x[2]).as_matrix();rot=d.xmat[oid].reshape(3,3)
        target=obj['position'][f]+rot@(center+turn@(base_p-center)+axis*x[3]);orientation=rot@turn@base_r
        error=np.r_[(d.xpos[wrist]-target)*1000,Rotation.from_matrix(d.xmat[wrist].reshape(3,3)@orientation.T).as_rotvec()*100]
        cosine=float((rr@d.xmat[torso].reshape(3,3)[:,2])[2]);contacts={}
        for c in stable_contacts(m,d):
            pair=tuple(sorted((int(c.geom1),int(c.geom2))));contacts[pair]=min(contacts.get(pair,np.inf),float(c.dist))
        projected=[]
        for body in bodies:
            v=landmarks.K@(landmarks.rotation@d.xpos[body]+landmarks.offset);projected.append(v[:2]/v[2])
        directions=[]
        for i in (0,1,3,4):
            if not all(landmarks.valid[f,indices[j]] for j in (i,i+1)):directions.extend([0.,0.]);continue
            observed=landmarks.detector[f,indices[i+1],:2]-landmarks.detector[f,indices[i],:2]
            predicted=projected[i+1]-projected[i]
            directions.extend((predicted/max(np.linalg.norm(predicted),1e-6)-observed/max(np.linalg.norm(observed),1e-6))*25)
        return error,cosine,contacts,np.asarray(directions),d.qpos.copy()

    def margin(pair):
        return .002 if oid in m.geom_bodyid[list(pair)] and any(m.body(int(m.geom_bodyid[g])).name.startswith('left_hand_') for g in pair) else 0. if oid in m.geom_bodyid[list(pair)] or any('ankle' in m.body(int(m.geom_bodyid[g])).name for g in pair) else .00002

    width=6+1+m.nbody+8
    sparsity=lil_matrix((width*len(frames)+4,len(seed)),dtype=int)
    for k in range(len(frames)):
        sparsity[k*width:(k+1)*width,:18]=1;sparsity[k*width:(k+1)*width,18+10*k:18+10*(k+1)]=1
    sparsity[-4:,:4]=1
    warm_calls=[0]
    def warm_residual(x):
        warm_calls[0]+=1
        rows=[]
        for k in range(len(frames)):
            error,cosine,contacts,directions,_=inspect(x,k);penetrations=np.zeros(m.nbody)
            for pair,gap in contacts.items():
                for g in pair:penetrations[m.geom_bodyid[g]]=max(penetrations[m.geom_bodyid[g]],margin(pair)-gap)
            rows.extend(np.r_[error,max(0.,np.cos(np.radians(10))-cosine)*1000,penetrations*3000,directions*.05])
        result=np.r_[rows,x[:2]*30,x[2]*.01,x[3]*30]
        if warm_calls[0]%100==0:
            print(json.dumps(dict(stage='warm_progress',calls=warm_calls[0],residual_norm=float(np.linalg.norm(result)),elapsed_seconds=time.monotonic()-started)),flush=True)
        return result
    x=seed.copy();known=[set(inspect(x,k)[2]) for k in range(len(frames))];rounds=[];best=None
    print(json.dumps(dict(stage='resumed',checkpoint=str(a.checkpoint),shared_finger_limit_deg=3)),flush=True)
    for iteration in range(16):
        pairs=[sorted(s) for s in known]
        def equalities(x):return np.concatenate([inspect(x,k)[0] for k in range(len(frames))])
        def inequalities(x):
            values=[(.12**2-float(x[:2]@x[:2]))*1000]
            for k in range(len(frames)):
                _,cosine,contacts,_,_=inspect(x,k);values.append((cosine-np.cos(np.radians(10)))*100)
                # Actual separation avoids flat gradients beyond contact margins.
                for pair in pairs[k]:
                    ga,gb=pair
                    if m.geom_type[ga]==mujoco.mjtGeom.mjGEOM_BOX and m.geom_type[gb]==mujoco.mjtGeom.mjGEOM_BOX:
                        gap,_=box_separation(d.geom_xpos[ga],d.geom_xmat[ga].reshape(3,3),m.geom_size[ga],d.geom_xpos[gb],d.geom_xmat[gb].reshape(3,3),m.geom_size[gb])
                    else:
                        # Preserve native non-box contact distances. Arbitrary
                        # geomDistance queries can enter unsupported dispatch paths.
                        gap=contacts.get(pair,.002)
                    contacts[pair]=float(gap)
                values.extend((contacts.get(pair,.002)-margin(pair))*1000 for pair in pairs[k])
                for finger in ('right_hand_thumb_','right_hand_middle_'):
                    gaps=[gap for pair,gap in contacts.items() if oid in m.geom_bodyid[list(pair)] and any(m.body(int(m.geom_bodyid[g])).name.startswith(finger) for g in pair)]
                    values.append((.0005-min(gaps,default=.006))*1000)
            arms=x[18:].reshape(-1,10)
            for k in range(1,len(frames)):
                delta=arms[k]-arms[k-1];limit=np.radians(3)*(frames[k]-frames[k-1]);values.extend(limit-delta);values.extend(limit+delta)
            return np.asarray(values)
        def objective(x):
            cost=10*float(x[11:18]@x[11:18])+1000*float(x[:2]@x[:2])+1000*x[3]**2+.05*float((x[18:]-seed[18:])@(x[18:]-seed[18:]))+.5*float((x[4:11]-idle_seed)@(x[4:11]-idle_seed))
            for k in range(len(frames)):
                _,cosine,_,directions,_=inspect(x,k)
                image_cost,_=landmarks.evaluate(m,d,frames[k],m.jnt_dofadr[joints])
                cost+=20*x[18+10*k+yaw]**2+20*(1-cosine)+.2*float(directions@directions)+image_cost
            return cost
        # Restore feasibility before visual refinement. Failed solver steps
        # cannot overwrite a better seed. Collision gates remain unchanged.
        before=x.copy()
        def merit(z):
            eq=equalities(z);iq=np.minimum(inequalities(z),0.)
            return float(eq@eq+iq@iq)
        before_merit=merit(before)
        radius=np.r_[[.015,.015,np.radians(15),.005],np.full(len(x)-4,np.radians(12))]
        lo=np.maximum(lower,x-radius);hi=np.minimum(upper,x+radius)
        # The penalty solve finds a nearby feasible region; exact constrained
        # polishing must start before numerical penalty minimization stalls.
        if before_merit>.1:
            fit=minimize(merit,x,method='L-BFGS-B',bounds=list(zip(lo,hi)),options=dict(maxiter=100,ftol=1e-12,gtol=1e-8,maxls=30))
        else:
            fit=minimize(objective,x,method='SLSQP',bounds=list(zip(lo,hi)),constraints=[dict(type='eq',fun=equalities),dict(type='ineq',fun=inequalities)],options=dict(maxiter=100,ftol=1e-9,eps=1e-7))
        for k in range(len(frames)):known[k].update(inspect(fit.x,k)[2])
        pairs=[sorted(s) for s in known]
        accepted_step=merit(fit.x)<=merit(before)+1e-10
        x=fit.x if accepted_step else before
        rows=[];poses=[]
        for k,f in enumerate(frames):
            error,cosine,contacts,directions,pose=inspect(x,k);depth=max([0.]+[-v for v in contacts.values()]);tilt=float(np.degrees(np.arccos(np.clip(cosine,-1,1))))
            passed=depth<=1e-8 and np.linalg.norm(error[:3])<=.01 and np.linalg.norm(error[3:])<=.01 and tilt<=10.000001 and np.linalg.norm(x[:2])<=.1200001
            rows.append(dict(frame=f,endpoint_checks_pass=bool(passed),penetration_m=depth,torso_tilt_deg=tilt,waist_yaw_deg=float(np.degrees(x[18+10*k+yaw])),
                             wrist_error_m=float(np.linalg.norm(error[:3])/1000),wrist_rotation_error_rad=float(np.linalg.norm(error[3:])/100),
                             root_delta_m=(plane@x[:2]).tolist(),root_delta_norm_m=float(np.linalg.norm(x[:2])),grip_orbit_delta_deg=float(np.degrees(x[2])),
                             grip_axis_shift_m=float(x[3]),arm_direction_residual=float(np.linalg.norm(directions)),seed='joint_contact_anchors'))
            poses.append(pose);known[k].update(contacts)
        violation=max(float(abs(equalities(x)).max()),max(0.,-float(inequalities(x).min())),max(r['penetration_m']*1000 for r in rows))
        summary=dict(iteration=iteration,accepted_step=bool(accepted_step),feasibility_squared=merit(x),solver_success=bool(fit.success),message=str(fit.message),elapsed_seconds=time.monotonic()-started,
                     passing_anchors=sum(r['endpoint_checks_pass'] for r in rows),violation_scaled=violation,results=rows)
        rounds.append(summary);print(json.dumps(summary),flush=True)
        (a.destination/'progress.json').write_text(json.dumps(summary,indent=2))
        np.savez(a.destination/'progress_state.tmp.npz',parameters=x,qpos=np.asarray(poses),frames=frames)
        (a.destination/'progress_state.tmp.npz').replace(a.destination/'progress_state.npz')
        if best is None or violation<best[0]:best=(violation,x.copy(),rows,np.asarray(poses))
        if all(r['endpoint_checks_pass'] for r in rows) and inequalities(x).min()>=-1e-5:break
    _,x,rows,poses=best
    for k,row in enumerate(rows):
        inspect(x,k)
        left=[g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith('left_hand_')]
        types=m.geom_contype[left].copy()
        try:
            m.geom_contype[left]=0
            support=grasp_check(m,d,oid)
        finally:m.geom_contype[left]=types
        row['static_gravity_feasible']=bool(support['gravity_feasible'])
        row['grasp_support_scope']='Right hand only; left-hand colliders excluded from force candidates, not from collision checks'
        row['endpoint_checks_pass'] &= row['static_gravity_feasible']
    for path,digest in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    np.savez(a.destination/'diagnostic_poses.npz',qpos=poses,frames=frames)
    anchor_step=float(np.degrees(abs(np.diff(x[18:].reshape(-1,10),axis=0))/np.diff(frames)[:,None]).max())
    report=dict(shared_finger_offsets_rad=x[11:18].tolist(),shared_finger_limit_deg=3,unused_hand_object_clearance_m=.002,shared_idle_arm_joint_names=[m.joint(j).name for j in idle],shared_idle_arm_angles_rad=x[4:11].tolist(),global_fit=True,input_sha256=hashes,results=rows,rounds=rounds,waist_yaw_limit_deg=20,placement_limit_m=.12,
                anchor_average_joint_step_deg=anchor_step,grip_axis_shift_limit_m=.03,final_minimum_inequality=float(inequalities(x).min()),all_anchor_checks_pass=all(r['endpoint_checks_pass'] for r in rows) and anchor_step<=3.000001 and inequalities(x).min()>=-1e-5,
                objective='Bounded feasibility restoration with non-regression; one shared placement, grasp orbit, axial offset, finger closure, and relaxed idle-arm posture; both observed arm directions and image landmarks; no phase labels',
                trajectory_modified=False,accepted=False,scope='Five contact anchors only; detailed room, full motion, support continuity and visual review pending')
    (a.destination/'reachability.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(complete=True,all_anchor_checks_pass=report['all_anchor_checks_pass'])),flush=True)


if __name__=='__main__':main()
