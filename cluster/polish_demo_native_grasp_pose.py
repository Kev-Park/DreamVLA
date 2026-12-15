"""Polish a saved pose using native contact manifolds with a detection margin.

Avoid direct native mesh-distance queries, which crashed on this bottle.
An absent pair has cleared the 1 mm detection margin; all newly detected
robot contacts are checked again after each solve.
"""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import minimize
from audit_demo_primitive_grasp import evaluate as manifold
from demo_box_separation import stable_contacts
from fit_demo_dreamcontrol_hands import kin, belongs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','poses','destination'):p.add_argument(k,type=Path)
    p.add_argument('--trial',type=int,required=True)
    a=p.parse_args();saved=np.load(a.poses);seed=saved['qpos'][a.trial].copy();frame=int(saved['source_frame'])
    paths=[a.source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz')]+[a.poses]
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    m=mujoco.MjModel.from_xml_path(str(paths[0]));m.opt.disableflags=0;m.opt.ccd_tolerance=1e-10;m.opt.ccd_iterations=200;m.geom_margin[:]=np.maximum(m.geom_margin,.001);m.pair_margin[:]=np.maximum(m.pair_margin,.001);d=mujoco.MjData(m)
    obj=np.load(paths[2]);oid=m.body('demo_object').id;mc=int(m.body_mocapid[oid]);pelvis=m.body('pelvis').id
    d.mocap_pos[mc]=obj['position'][frame];d.mocap_quat[mc]=obj['quaternion_wxyz'][frame]
    prefixes=tuple('right_'+s for s in ('shoulder_','elbow_','wrist_','hand_'))
    joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(prefixes) and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    adr=m.jnt_qposadr[joints];assert len(joints)==14
    # A 0.005-rad neighborhood could not clear the measured 2.23-mm cylinder
    # penetration. Keep the search local (1.43 degrees) while permitting clearance.
    max_change=.025
    lo=np.maximum(-max_change,m.jnt_range[joints,0]-seed[adr]);hi=np.minimum(max_change,m.jnt_range[joints,1]-seed[adr])
    robot={g for g in range(m.ngeom) if belongs(m,int(m.geom_bodyid[g]),pelvis) and m.geom_contype[g]}
    mutable={g for g in robot if m.body(int(m.geom_bodyid[g])).name.startswith(prefixes)}
    def state(x):
        d.qpos[:]=seed;d.qpos[adr]+=x;kin(m,d)
        contacts={}
        for c in stable_contacts(m,d):
            pair=tuple(sorted((int(c.geom1),int(c.geom2))))
            if any(g in robot for g in pair):contacts[pair]=min(contacts.get(pair,float('inf')),float(c.dist))
        return contacts
    initial=state(np.zeros(len(joints)));pairs={pair for pair,gap in initial.items() if gap<.0001 and any(g in mutable for g in pair)}
    if not pairs:raise ValueError('No movable near-contact pairs to polish')
    x=np.zeros(len(joints));rounds=[];accepted=False
    for iteration in range(5):
        fixed_pairs=sorted(pairs)
        def constraints(offset):
            contacts=state(offset);gaps=[]
            for first,second in fixed_pairs:
                gap=contacts.get((first,second),.001)
                gaps.append(gap-.00002)
            return np.array(gaps)*1000
        fit=minimize(lambda offset:float(offset@offset),x,method='SLSQP',bounds=list(zip(lo,hi)),
            constraints=[dict(type='ineq',fun=constraints)],options=dict(maxiter=150,ftol=1e-13,eps=1e-6))
        x=fit.x;current=state(x);depth=max([0.]+[-v for v in current.values()]);pose=d.qpos.copy();support=manifold(m,d,oid)
        feasible=bool(np.min(constraints(x))>=-1e-7)
        rounds.append(dict(iteration=iteration,solver_success=bool(fit.success),message=str(fit.message),
            checked_pairs=len(fixed_pairs),minimum_constraint_mm=float(np.min(constraints(x))),maximum_penetration_m=depth,
            gravity_feasible=support['gravity_feasible'],max_joint_change_rad=float(abs(x).max())))
        print('POLISH',rounds[-1],flush=True)
        if feasible and depth<=1e-8 and support['gravity_feasible']:
            accepted=True;break
        pairs.update(pair for pair,gap in current.items() if gap<.0001 and any(g in mutable for g in pair))
    state(x);wrist=m.body('right_wrist_yaw_link').id;R=d.xmat[oid].reshape(3,3)
    relative=dict(position=(R.T@(d.xpos[wrist]-d.xpos[oid])).tolist(),rotation=(R.T@d.xmat[wrist].reshape(3,3)).tolist())
    for path,h in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    a.destination.mkdir(parents=True,exist_ok=False)
    np.savez(a.destination/'polished_pose.npz',qpos=pose,source_frame=frame)
    (a.destination/'pose_polish.json').write_text(json.dumps(dict(complete=True,single_pose_checks_pass=accepted,
        accepted_trajectory=False,source_frame=frame,rounds=rounds,object_relative_wrist=relative,
        input_sha256=hashes,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        maximum_allowed_joint_change_rad=max_change,joint_changes=dict(zip([m.joint(j).name for j in joints],map(float,x))),
        limitations=['Single pose/source scene only; registered detailed-room audit and trajectory checks remain required.',
                     'Static force feasibility uses near contacts and does not certify loaded dynamics.']),indent=2))


if __name__=='__main__':main()
