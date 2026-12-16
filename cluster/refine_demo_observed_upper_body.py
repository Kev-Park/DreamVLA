"""Improve source-image fidelity even when the input pose is already feasible.

Fixed root/legs, scene and object. Preserve the current object-relative grasp
at observed contact; use the previously recorded continuous approach cue.
Only retain source-objective improvements passing endpoint and segment checks.
Full interpolated audits and synchronized video review remain mandatory.
"""
import argparse,hashlib,json,time
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from demo_box_separation import stable_contacts
from demo_fit_room_proxies import build
from demo_source_landmark_objective import SourceLandmarks
from fit_demo_dreamcontrol_hands import kin,belongs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','prior','alignment','registration','room','destination'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    paths=[a.source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz','contact_targets.json')]
    paths += [a.registration,a.room,Path(__file__),Path(__file__).with_name('demo_fit_room_proxies.py'),Path(__file__).with_name('demo_box_separation.py')]
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    motion=dict(np.load(paths[1]));original=motion['qpos'];result=original.copy();n=len(result)
    obj=np.load(paths[2]);cue=json.loads(paths[3].read_text());weight=np.asarray(cue['contact_weight'])
    assert len(weight)==n and np.all((weight>=0)&(weight<=1))
    native=mujoco.MjModel.from_xml_path(str(paths[0]));pelvis=native.body('pelvis').id
    names=[native.geom(g).name for g in range(native.ngeom) if belongs(native,int(native.geom_bodyid[g]),pelvis)
           and (native.geom_contype[g] or native.geom_conaffinity[g])]
    m,room=build(paths[0],a.room,a.registration,result,names,native_contacts=True)
    m.opt.ccd_tolerance=1e-10;m.opt.ccd_iterations=200
    m.geom_margin[:]=np.maximum(m.geom_margin,.002);m.pair_margin[:]=np.maximum(m.pair_margin,.002)
    d=mujoco.MjData(m);oid=m.body('demo_object').id;mc=m.body_mocapid[oid]
    joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(('waist_','right_shoulder_','right_elbow_','right_wrist_')) and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    assert len(joints)==10
    qa=m.jnt_qposadr[joints];dofs=m.jnt_dofadr[joints];yaw=joints.index(m.joint('waist_yaw_joint').id)
    wrist=m.body('right_wrist_yaw_link').id;torso=m.body('torso_link').id
    rr=np.asarray(json.loads(a.registration.read_text())['rigid_transform']['rotation'])
    landmarks=SourceLandmarks(m,a.alignment,a.prior,n);landmarks.weight=.02;hashes.update(landmarks.input_sha256)
    mutable={int(m.jnt_bodyid[j]) for j in joints}
    def controllable(pair):return any(belongs(m,int(m.geom_bodyid[g]),b) for g in pair for b in mutable)
    a.destination.mkdir(parents=True,exist_ok=False)
    rows=[];started=time.monotonic()
    for frame in range(n):
        fixed=result[frame].copy();d.qpos[:]=fixed;d.mocap_pos[mc]=obj['position'][frame];d.mocap_quat[mc]=obj['quaternion_wxyz'][frame];kin(m,d)
        grip_position=d.xpos[wrist].copy();grip_rotation=d.xmat[wrist].reshape(3,3).copy()
        target=weight[frame]*grip_position+(1-weight[frame])*np.asarray(cue['working_wrist_targets'][frame])
        tolerance=(1-weight[frame])*.10+weight[frame]*1e-7
        angle_tolerance=(1-weight[frame])*np.pi+weight[frame]*1e-6
        lower=np.maximum(m.jnt_range[joints,0],original[frame,qa]-np.radians(12))
        upper=np.minimum(m.jnt_range[joints,1],original[frame,qa]+np.radians(12))
        lower[yaw]=max(lower[yaw],-np.radians(20));upper[yaw]=min(upper[yaw],np.radians(20))
        for nb in (frame-1,frame+1):
            if 0<=nb<n:
                lower=np.maximum(lower,result[nb,qa]-np.radians(3.00001));upper=np.minimum(upper,result[nb,qa]+np.radians(3.00001))
        # Preserve reachability of every future source sample under the same
        # speed bound. Checking only the next sample can trap the following
        # frame when the source already travels at the allowed maximum speed.
        if frame+1<n:
            radius=np.arange(1,n-frame)[:,None]*np.radians(3.00001)
            lower=np.maximum(lower,np.max(original[frame+1:,qa]-radius,axis=0))
            upper=np.minimum(upper,np.min(original[frame+1:,qa]+radius,axis=0))
        if np.any(lower>upper+1e-9):
            raise ValueError(f'Infeasible continuity bounds at frame {frame}: {(lower-upper).tolist()}')
        lower=np.minimum(lower,upper)
        initial=np.clip(fixed[qa],lower,upper);free=upper-lower>1e-8
        initial[~free]=(lower[~free]+upper[~free])*.5
        def expand(z):
            x=initial.copy();x[free]=z;return x
        def state(x):
            d.qpos[:]=fixed;d.qpos[qa]=x
            d.mocap_pos[mc]=obj['position'][frame];d.mocap_quat[mc]=obj['quaternion_wxyz'][frame];kin(m,d)
            error=d.xpos[wrist]-target
            rotation=Rotation.from_matrix(d.xmat[wrist].reshape(3,3)@grip_rotation.T).as_rotvec()
            tilt=float(np.degrees(np.arccos(np.clip((rr@d.xmat[torso].reshape(3,3)[:,2])[2],-1,1))))
            pairs={}
            for c in stable_contacts(m,d):
                pair=tuple(sorted((int(c.geom1),int(c.geom2))))
                if controllable(pair):pairs[pair]=min(pairs.get(pair,np.inf),float(c.dist))
            # The independent audit found a finger/object overlap at frame
            # 97.5 despite clear endpoints. Constrain both adjoining segments
            # using the same quaternion-aware interpolation as that audit.
            endpoint=d.qpos.copy()
            for nb in (frame-1,frame+1):
                if not 0<=nb<n:continue
                velocity=np.zeros(m.nv)
                mujoco.mj_differentiatePos(m,velocity,1.,endpoint,result[nb])
                q0=obj['quaternion_wxyz'][frame];q1=obj['quaternion_wxyz'][nb]
                if q0@q1<0:q1=-q1
                for fraction in (.25,.5,.75):
                    d.qpos[:]=endpoint
                    mujoco.mj_integratePos(m,d.qpos,velocity,fraction)
                    d.mocap_pos[mc]=(1-fraction)*obj['position'][frame]+fraction*obj['position'][nb]
                    quaternion=(1-fraction)*q0+fraction*q1
                    d.mocap_quat[mc]=quaternion/np.linalg.norm(quaternion);kin(m,d)
                    for c in stable_contacts(m,d):
                        pair=tuple(sorted((int(c.geom1),int(c.geom2))))
                        if controllable(pair):pairs[pair]=min(pairs.get(pair,np.inf),float(c.dist))
            # Landmark evaluation must see the endpoint, not the last sample.
            d.qpos[:]=endpoint;d.mocap_pos[mc]=obj['position'][frame]
            d.mocap_quat[mc]=obj['quaternion_wxyz'][frame];kin(m,d)
            return error,rotation,tilt,pairs
        def objective(x):
            error,rotation,tilt,pairs=state(x)
            image,_=landmarks.evaluate(m,d,frame,dofs)
            return image+1e5*(1-weight[frame])*float(error@error)+2*float((x-fixed[qa])@(x-fixed[qa]))+2*x[yaw]**2
        def checked(x):
            error,rotation,tilt,pairs=state(x)
            violation=max(np.linalg.norm(error)-tolerance,np.linalg.norm(rotation)-angle_tolerance,
                          (tilt-12.000001)/100,max([-v for v in pairs.values()]+[0.])-1e-7)
            return dict(violation=float(violation),position_error_m=float(np.linalg.norm(error)),
                        rotation_error_rad=float(np.linalg.norm(rotation)),torso_tilt_deg=tilt,
                        maximum_controllable_penetration_m=max([-v for v in pairs.values()]+[0.]),objective=objective(x))
        baseline=checked(initial);best=initial.copy();best_row=baseline;known=set(state(initial)[3]);attempts=[]
        for attempt in range(2):
            if not np.any(free):break
            ordered=sorted(known)
            def constraints(z):
                error,rotation,tilt,pairs=state(expand(z))
                return np.r_[(tolerance/np.sqrt(3)-error)*1000,
                             (tolerance/np.sqrt(3)+error)*1000,
                             (angle_tolerance/np.sqrt(3)-rotation)*100,
                             (angle_tolerance/np.sqrt(3)+rotation)*100,
                             12.000001-tilt,
                             [(pairs.get(pair,.002)+1e-8)*1000 for pair in ordered]]
            fit=minimize(lambda z:objective(expand(z)),best[free],method='SLSQP',
                         bounds=list(zip(lower[free],upper[free])),constraints=[dict(type='ineq',fun=constraints)],
                         options=dict(maxiter=35,ftol=1e-7,eps=1e-6))
            proposal=expand(fit.x);row=checked(proposal)
            attempts.append(dict(solver_success=bool(fit.success),message=str(fit.message),**row))
            if row['violation']<=1e-7 and (best_row['violation']>1e-7 or row['objective']<best_row['objective']):best=proposal;best_row=row
            new=set(state(proposal)[3])-known;known.update(new)
            if not new:break
        result[frame,qa]=best
        rows.append(dict(frame=frame,before=baseline,after=best_row,attempts=attempts,
                         maximum_joint_change_deg=float(np.degrees(abs(best-fixed[qa])).max())))
        if frame%10==0 or frame==n-1:
            progress=dict(frame=frame,frames=n,elapsed_seconds=time.monotonic()-started,
                          improved_frames=sum(bool(r['after']['objective']<r['before']['objective']-1e-6) for r in rows),latest=rows[-1])
            (a.destination/'progress.json').write_text(json.dumps(progress,indent=2));print(json.dumps(progress),flush=True)
            np.savez(a.destination/'motion_checkpoint.tmp.npz',qpos=result,fps=motion['fps'],fitted_frames=np.arange(frame+1))
            (a.destination/'motion_checkpoint.tmp.npz').replace(a.destination/'motion_checkpoint.npz')
    for p,h in hashes.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    for name in ('scene.xml','object_motion.npz','human_parameters.npz','scene_parameters.json','retarget_receipt.json','hand_model.json','environment','bottle_parameters.json','contact_targets.json'):
        item=a.source/name
        if item.exists():(a.destination/name).symlink_to(item.resolve(),target_is_directory=item.is_dir())
    motion.update(qpos=result,joint_positions=result[:,7:]);motion.pop('body_positions',None)
    np.savez(a.destination/'g1_motion.npz',**motion)
    (a.destination/'frame_checks.json').write_text(json.dumps(rows,indent=2))
    receipt=dict(candidate_only=True,accepted=False,source=str(a.source.resolve()),input_sha256=hashes,
                 root_legs_fingers_scene_object_and_timing_unchanged=True,
                 improved_frames=sum(bool(r['after']['objective']<r['before']['objective']-1e-6) for r in rows),
                 infeasible_endpoint_frames=[r['frame'] for r in rows if r['after']['violation']>1e-7],
                 objective='Continue source-image and continuous approach-target optimization after feasibility; check endpoints and quarter-frame samples of both adjoining segments.',
                 collision_constraint_fractions=[0,.25,.5,.75,1],
                 output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
                 limitations=['Finite sampled constraints are not continuous-time collision certification. Full independent audits and full comparative video required.',
                              'Human landmarks are uncertain embodiment guidance, not robot ground truth.'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
