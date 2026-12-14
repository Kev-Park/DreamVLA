"""Phase-free bounded finger corrections with neighboring-frame continuity."""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from fit_demo_dreamcontrol_hands import kin
from demo_box_separation import stable_contacts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    a=p.parse_args();source=a.source.resolve()
    paths=[source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz')]
    if (source/'motion_adaptation_receipt.json').exists():paths.append(source/'motion_adaptation_receipt.json')
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m);m.opt.disableflags=0
    values=dict(np.load(paths[1]));q=values['qpos'];o=np.load(paths[2]);fps=float(values['fps'])
    obj=m.body('demo_object').id;mc=int(m.body_mocapid[obj])
    joints=[j for j in range(m.njnt) if m.joint(j).name.startswith('right_hand_') and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    qa=m.jnt_qposadr[joints]
    hand=[g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith('right_hand_') and m.geom_contype[g]]
    objects=np.flatnonzero(m.geom_bodyid==obj)
    pairs=[(g,int(h)) for g in hand for h in objects]
    deltas=np.zeros((len(q),len(joints)));step=.9/fps;reports=[]
    for sweep,order in enumerate((range(len(q)),range(len(q)-1,-1,-1),range(len(q)))):
        for f in order:
            lower=np.maximum(-.2,m.jnt_range[joints,0]-q[f,qa]);upper=np.minimum(.2,m.jnt_range[joints,1]-q[f,qa])
            neighbors=[n for n in (f-1,f+1) if 0<=n<len(q)]
            for n in neighbors:
                lower=np.maximum(lower,deltas[n]-step);upper=np.minimum(upper,deltas[n]+step)
            if np.any(lower>=upper):raise ValueError('Continuity bounds infeasible')
            def residual(x):
                current=q[f].copy();current[qa]+=x
                samples=[(current,o['position'][f],o['quaternion_wxyz'][f])]
                for n in neighbors:
                    neighbor=q[n].copy();neighbor[qa]+=deltas[n]
                    velocity=np.zeros(m.nv);mujoco.mj_differentiatePos(m,velocity,1.,current,neighbor)
                    r=o['quaternion_wxyz'][f];s=o['quaternion_wxyz'][n];s=s if r@s>=0 else -s
                    for fraction in (.25,.5,.75):
                        pose=current.copy();mujoco.mj_integratePos(m,pose,velocity,fraction)
                        rotation=(1-fraction)*r+fraction*s;rotation/=np.linalg.norm(rotation)
                        samples.append((pose,(1-fraction)*o['position'][f]+fraction*o['position'][n],rotation))
                gaps=[];contact_rows=[]
                for pose,pos,rot in samples:
                    d.qpos[:]=pose;d.mocap_pos[mc]=pos;d.mocap_quat[mc]=rot;kin(m,d)
                    gaps.extend(max(.0001-mujoco.mj_geomDistance(m,d,g,h,.02,None),0.)*1000 for g,h in pairs)
                    # Include observed self/environment contacts, with fixed vector size.
                    by_geom={g:0. for g in hand}
                    for c in stable_contacts(m,d):
                        for g in (int(c.geom1),int(c.geom2)):
                            if g in by_geom:by_geom[g]=max(by_geom[g],-float(c.dist)*1000)
                    contact_rows.extend(by_geom.values())
                continuity=np.concatenate([(x-deltas[n])*2 for n in neighbors])
                return np.r_[gaps,contact_rows,max(gaps)*np.sqrt(len(gaps)),x*.5,continuity]
            def jacobian(x):
                columns=[]
                for j in range(len(x)):
                    left=x.copy();right=x.copy();left[j]=max(lower[j],x[j]-.001);right[j]=min(upper[j],x[j]+.001)
                    columns.append((residual(right)-residual(left))/(right[j]-left[j]))
                return np.column_stack(columns)
            initial=np.clip(deltas[f],lower+.05*(upper-lower),upper-.05*(upper-lower))
            fit=least_squares(residual,initial,jac=jacobian,bounds=(lower,upper),max_nfev=40,ftol=1e-7,xtol=1e-7,gtol=1e-7)
            before=residual(deltas[f]);after=residual(fit.x)
            if after@after < before@before:deltas[f]=fit.x
            reports.append(dict(sweep=sweep,frame=f,success=bool(fit.success),evaluations=fit.nfev))
            if f%30==0:print('FINGER_SWEEP',sweep,f,float(np.max(np.abs(deltas[f]))),flush=True)
    proposed=q.copy();proposed[:,qa]+=deltas;body=[]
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
                changed_joint_names=[m.joint(j).name for j in joints],frames=len(q),frame_solver_reports=reports,
                max_offset_rad=float(np.max(np.abs(deltas))),max_offset_step_rad=float(np.max(np.abs(np.diff(deltas,axis=0)))),
                objective='All hand/object distances at native and neighboring quarter frames:100um hinge*1000, max weighted sqrt(pair-sample count); all observed hand contacts; offset*.5, neighbor differences*2; correction speed <=0.9rad/s and +/-0.2rad relative to parent; three directional sweeps',
                root_arms_object_track_unchanged=True,
                limitations=['Full interpolated audit and three-panel video required before acceptance.',
                             'No force closure, dynamic stability or task-semantic certification.'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(report,indent=2))
    print('CONTINUOUS_FINGER_COMPLETE',flush=True)


if __name__=='__main__':main()
