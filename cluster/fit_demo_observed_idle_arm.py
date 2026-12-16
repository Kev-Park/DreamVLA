"""Fit a shared non-grasping-arm posture to observed directions and clearance.

Fixed robot root/legs/torso, working arm, fingers, object and environment.
Counterexample frames from a 120 Hz scan refine the same seven arm parameters.
No task-phase labels or changes to recorded interaction timing.
"""
import argparse,hashlib,json,time
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from demo_box_separation import stable_contacts
from demo_fit_room_proxies import build
from demo_source_landmark_objective import SourceLandmarks
from fit_demo_dreamcontrol_hands import kin,belongs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','prior','alignment','registration','room','destination'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    files=[a.source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz')]
    files += [a.registration,a.room,Path(__file__),Path(__file__).with_name('demo_fit_room_proxies.py'),Path(__file__).with_name('demo_box_separation.py')]
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    values=dict(np.load(files[1]));q=values['qpos'];objects=np.load(files[2]);n=len(q)
    original=mujoco.MjModel.from_xml_path(str(files[0]))
    base=original.body('left_shoulder_pitch_link').id
    names=[original.geom(g).name for g in range(original.ngeom) if belongs(original,int(original.geom_bodyid[g]),base)
           and (original.geom_contype[g] or original.geom_conaffinity[g])]
    m,room=build(files[0],a.room,a.registration,q,names,native_contacts=True)
    m.opt.ccd_tolerance=1e-10;m.opt.ccd_iterations=200
    m.geom_margin[:]=np.maximum(m.geom_margin,.003);m.pair_margin[:]=np.maximum(m.pair_margin,.003)
    d=mujoco.MjData(m);oid=m.body('demo_object').id;mc=m.body_mocapid[oid]
    joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(('left_shoulder_','left_elbow_','left_wrist_'))
            and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    assert len(joints)==7
    qa=m.jnt_qposadr[joints];geoms=[m.geom(name).id for name in names]
    observed=SourceLandmarks(m,a.alignment,a.prior,n);hashes.update(observed.input_sha256)
    mapping=list(json.loads(a.alignment.read_text())['mapping'].values())
    bodies=[m.body('left_'+part).id for part in ('shoulder_pitch_link','elbow_link','wrist_yaw_link')]
    ids=[mapping.index(m.body(b).name) for b in bodies]
    rest=np.zeros(7);rest[joints.index(m.joint('left_shoulder_roll_joint').id)]=.15
    rest[joints.index(m.joint('left_elbow_joint').id)]=.1
    lower=m.jnt_range[joints,0].copy();upper=m.jnt_range[joints,1].copy()
    # Keep the unused arm near a relaxed side posture; do not solve by folding
    # it behind the head or wrist contortions invisible in a two-dimensional fit.
    lower=np.maximum(lower,rest-np.radians([50,40,60,45,35,35,35]))
    upper=np.minimum(upper,rest+np.radians([50,40,60,60,35,35,35]))
    states=[]
    for f in range(n):
        for t in ([0,.25,.5,.75] if f<n-1 else [0]):
            nb=min(f+1,n-1);pose=q[f].copy();v=np.zeros(m.nv)
            mujoco.mj_differentiatePos(m,v,1.,q[f],q[nb]);mujoco.mj_integratePos(m,pose,v,t)
            r=objects['quaternion_wxyz'][f];s=objects['quaternion_wxyz'][nb]
            if r@s<0:s=-s
            quat=(1-t)*r+t*s;quat/=np.linalg.norm(quat)
            states.append((f,t,pose,(1-t)*objects['position'][f]+t*objects['position'][nb],quat))
    selected=set(range(0,len(states),24))|{len(states)-1}
    def inspect(x,index):
        f,t,pose,pos,quat=states[index];d.qpos[:]=pose;d.qpos[qa]=x;d.mocap_pos[mc]=pos;d.mocap_quat[mc]=quat;kin(m,d)
        gaps={g:.003 for g in geoms}
        for c in stable_contacts(m,d):
            for g in (int(c.geom1),int(c.geom2)):
                if g in gaps:gaps[g]=min(gaps[g],float(c.dist))
        pixels=[]
        for body in bodies:
            camera=observed.K@(observed.rotation@d.xpos[body]+observed.offset)
            assert camera[2]>.01;pixels.append(camera[:2]/camera[2])
        directions=[]
        for i in (0,1):
            if not all(observed.valid[f,ids[j]] for j in (i,i+1)):
                directions.extend([0.,0.]);continue
            target=observed.detector[f,ids[i+1],:2]-observed.detector[f,ids[i],:2]
            prediction=pixels[i+1]-pixels[i]
            directions.extend((prediction/max(np.linalg.norm(prediction),1e-6)-target/max(np.linalg.norm(target),1e-6))*5)
        return np.array(list(gaps.values())),np.array(directions)
    rounds=[];x=np.clip(rest,lower+1e-9,upper-1e-9);started=time.monotonic()
    for iteration in range(4):
        indices=sorted(selected)
        def residual(x):
            rows=[]
            for i in indices:
                gaps,directions=inspect(x,i)
                rows.extend(np.r_[np.maximum(.0005-gaps,0)*3000,directions])
            return np.r_[rows,(x-rest)*2]
        fit=least_squares(residual,x,bounds=(lower,upper),max_nfev=100,ftol=1e-8,xtol=1e-8,gtol=1e-8)
        x=fit.x;failures=[];image=[]
        for i in range(len(states)):
            gaps,directions=inspect(x,i);depth=max(0.,-float(min(gaps)));image.append(float(np.linalg.norm(directions))/5)
            if depth>1e-7:failures.append((depth,i))
        worst=sorted(failures,reverse=True)[:12];selected.update(i for depth,i in worst)
        row=dict(iteration=iteration,solver_success=bool(fit.success),evaluations=fit.nfev,
                 maximum_left_arm_penetration_m=max((depth for depth,i in failures),default=0.),
                 failing_samples=len(failures),worst=[dict(depth_m=depth,frame=states[i][0],fraction=states[i][1]) for depth,i in worst],
                 mean_projected_direction_error=float(np.mean(image)),arm_angles_deg=np.degrees(x).tolist(),elapsed_seconds=time.monotonic()-started)
        rounds.append(row);print(json.dumps(row),flush=True)
        if not failures:break
    for p,h in hashes.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    result=q.copy();result[:,qa]=x
    a.destination.mkdir(parents=True,exist_ok=False)
    for name in ('scene.xml','object_motion.npz','human_parameters.npz','scene_parameters.json','retarget_receipt.json','hand_model.json','environment','bottle_parameters.json','contact_targets.json'):
        item=a.source/name
        if item.exists():(a.destination/name).symlink_to(item.resolve(),target_is_directory=item.is_dir())
    values.update(qpos=result,joint_positions=result[:,7:]);values.pop('body_positions',None)
    np.savez(a.destination/'g1_motion.npz',**values)
    receipt=dict(candidate_only=True,accepted=False,source=str(a.source.resolve()),input_sha256=hashes,
                 modified_joints=[m.joint(j).name for j in joints],shared_posture_across_all_frames=True,
                 root_torso_legs_working_arm_fingers_object_scene_timing_unchanged=True,rounds=rounds,
                 output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
                 limitations=['Agent reconstruction candidate, not trained-policy evaluation.',
                              'Full robot audits, video comparison and image alignment required; arm-only fit checks do not certify full motion.'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
