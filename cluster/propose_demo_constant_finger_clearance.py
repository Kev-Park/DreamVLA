"""Bounded constant finger offsets; diagnostic candidate, never auto-accepted."""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from fit_demo_dreamcontrol_hands import kin


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    a=p.parse_args();source=a.source.resolve()
    paths=[source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz','dense_collision_audit.json')]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m)
    values=dict(np.load(paths[1]));q=values['qpos'];o=np.load(paths[2])
    audit=json.loads(paths[3].read_text());obj=m.body('demo_object').id;mc=int(m.body_mocapid[obj])
    joints=[j for j in range(m.njnt) if m.joint(j).name.startswith('right_hand_') and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    qa=m.jnt_qposadr[joints]
    times=sorted(set((f,0.) for f in range(len(q))) | {(r['frame'],r['fraction']) for r in audit['worst_pairs'].values()})
    hand=[g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith('right_hand_') and m.geom_contype[g]]
    other=[g for g in range(m.ngeom) if g not in hand and m.geom_contype[g]]
    poses=[];positions=[];rotations=[];velocity=np.zeros(m.nv);pairs=set()
    for f,t in times:
        seed=q[f].copy();n=min(f+1,len(q)-1)
        if t:
            mujoco.mj_differentiatePos(m,velocity,1.,q[f],q[n]);mujoco.mj_integratePos(m,seed,velocity,t)
        pos=(1-t)*o['position'][f]+t*o['position'][n]
        r=o['quaternion_wxyz'][f];s=o['quaternion_wxyz'][n];s=s if r@s>=0 else -s
        rot=(1-t)*r+t*s;rot/=np.linalg.norm(rot)
        poses.append(seed);positions.append(pos);rotations.append(rot)
        d.qpos[:]=seed;d.mocap_pos[mc]=pos;d.mocap_quat[mc]=rot;kin(m,d)
        for g in hand:
            for h in other:
                # Exclude adjacent same-hand/forearm geometry; full audit remains mandatory.
                if m.geom_bodyid[h]!=obj: continue
                if mujoco.mj_geomDistance(m,d,g,h,.015,None)<.015:pairs.add((g,h))
    pairs=sorted(pairs)
    if not pairs:raise ValueError('No nearby hand/object pairs')
    def residual(delta):
        rows=[]
        for seed,pos,rot in zip(poses,positions,rotations):
            d.qpos[:]=seed;d.qpos[qa]+=delta;d.mocap_pos[mc]=pos;d.mocap_quat[mc]=rot;kin(m,d)
            for g,h in pairs:
                gap=mujoco.mj_geomDistance(m,d,g,h,.02,None)
                rows.append(max(.0001-gap,0.)*1000.)
        # Penalize the worst pair as well as aggregate intersections.
        return np.r_[rows,max(rows,default=0.)*np.sqrt(len(rows)),delta*.5]
    lower=np.maximum(-.2,np.max(m.jnt_range[joints,0]-q[:,qa],axis=0))
    upper=np.minimum(.2,np.min(m.jnt_range[joints,1]-q[:,qa],axis=0))
    # Avoid near-zero trust-region steps when the unchanged pose is on a bound.
    initial=np.clip(np.zeros(len(joints)),lower+.1*(upper-lower),upper-.1*(upper-lower))
    baseline_residual=residual(np.zeros(len(joints)))
    def jacobian(delta):
        columns=[]
        for j in range(len(delta)):
            left=delta.copy();right=delta.copy()
            left[j]=max(lower[j],delta[j]-.001);right[j]=min(upper[j],delta[j]+.001)
            columns.append((residual(right)-residual(left))/(right[j]-left[j]))
        return np.column_stack(columns)
    fit=least_squares(residual,initial,jac=jacobian,bounds=(lower,upper),max_nfev=100,
                      ftol=1e-8,xtol=1e-8,gtol=1e-8)
    proposed=q.copy();proposed[:,qa]+=fit.x
    body=[]
    for f,pose in enumerate(proposed):
        d.qpos[:]=pose;d.mocap_pos[mc]=o['position'][f];d.mocap_quat[mc]=o['quaternion_wxyz'][f]
        mujoco.mj_kinematics(m,d);body.append(d.xpos.copy())
    for key in ('foot_contact','orientation_errors_radians','fit_errors_m'):
        if key in values:values['inherited_'+key]=values.pop(key)
    values.update(qpos=proposed,joint_positions=proposed[:,7:],body_positions=np.asarray(body))
    if any(hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[str(p)] for p in paths):raise ValueError('Input changed')
    a.destination.mkdir(parents=True,exist_ok=False)
    for name in ('scene.xml','object_motion.npz','human_parameters.npz','scene_parameters.json','retarget_receipt.json','hand_model.json','manual_path_edits.json','environment','bottle_parameters.json'):
        if (source/name).exists():(a.destination/name).symlink_to((source/name).resolve(),target_is_directory=(source/name).is_dir())
    np.savez(a.destination/'g1_motion.npz',**values)
    report=dict(candidate_only=True,accepted=False,input_sha256=hashes,
                output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
                changed_joint_names=[m.joint(j).name for j in joints],constant_offsets_rad=fit.x.tolist(),
                optimizer_success=bool(fit.success),optimizer_message=str(fit.message),evaluations=fit.nfev,
                baseline_squared_residual=float(baseline_residual@baseline_residual),final_squared_residual=float(fit.fun@fit.fun),
                sample_count=len(times),pair_count=len(pairs),frames=len(q),
                objective='100um clearance hinge*1000 at all native frames plus audited worst times; worst residual weighted sqrt(pair-sample count); constant offset*.5, bounded +/-0.2rad; Jacobian step 0.001rad',
                root_arms_object_track_unchanged=True,
                limitations=['Sampled initialization only; full collision audit and three-panel video required.',
                             'No force closure, dynamic stability or task-semantic certification.'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
