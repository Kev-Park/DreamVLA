"""Leg-only IK candidate correcting measured registered-room support offsets."""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','audit','replay_receipt','destination'):p.add_argument(name,type=Path)
    a=p.parse_args();source=a.source.resolve()
    inputs=[source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz')]
    inputs += [a.audit/'room_hull_audit.json',a.audit/'foot_support_samples.json',a.replay_receipt]
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    audit=json.loads(inputs[3].read_text());registration=json.loads(a.replay_receipt.read_text())
    if not audit['complete'] or not audit['foot_support']['available']:raise ValueError('Incomplete support audit')
    for p in inputs[:3]+[a.replay_receipt]:
        if audit['input_sha256'].get(str(p.resolve()))!=hashes[str(p.resolve())]:raise ValueError('Audit/source mismatch')
    rows=json.loads(inputs[4].read_text());native={r['frame']:r for r in rows if r['fraction']==0}
    # Clear interval minima as well as recorded endpoints. Joint interpolation
    # can dip below the support surface even when both endpoint poses are clear.
    support_gap={side:{f:float(r[side+'_minimum_gap_m']) for f,r in native.items()}
                 for side in ('left','right')}
    for row in rows:
        for f in ([row['frame']] if row['fraction']==0 else [row['frame'],row['frame']+1]):
            for side in support_gap:
                support_gap[side][f]=min(support_gap[side][f],float(row[side+'_minimum_gap_m']))
    m=mujoco.MjModel.from_xml_path(str(inputs[0]));d=mujoco.MjData(m)
    values=dict(np.load(inputs[1]));q=values['qpos'];proposed=q.copy();objects=np.load(inputs[2])
    if set(native)!=set(range(len(q))):raise ValueError('Incomplete native support coverage')
    up=np.asarray(registration['rigid_transform']['rotation']).T@np.array([0.,0.,1.])
    changed=[];reports=[]
    for side in ('left','right'):
        joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(tuple(side+'_'+part for part in ('hip_','knee_','ankle_')))
                and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
        if len(joints)!=6:raise ValueError('Expected six-joint leg')
        qa=m.jnt_qposadr[joints];changed.extend(joints);foot=m.body(side+'_ankle_roll_link').id;previous=np.zeros(6)
        # The support-only candidate brought the thigh into the resting hand.
        # Include both hands against this leg without changing either arm.
        hand_geoms=[g for g in range(m.ngeom) if '_hand_' in m.body(int(m.geom_bodyid[g])).name and m.geom_contype[g]]
        leg_geoms=[g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith(
            tuple(side+'_'+part for part in ('hip_','knee_','ankle_'))) and m.geom_contype[g]]
        clearance_pairs=[(g,h) for g in hand_geoms for h in leg_geoms]
        for f,seed in enumerate(q):
            gap=support_gap[side][f];shift=max(0.,.0001-gap)
            if shift>.03:raise ValueError('Support shift outside small correction hypothesis')
            d.qpos[:]=seed;mujoco.mj_kinematics(m,d)
            target=d.xpos[foot].copy()+up*shift;orientation=d.xmat[foot].reshape(3,3).copy()
            # The prior candidate saturated the knee's correction bound while
            # remaining well inside its physical range. Retain physical limits.
            lo=np.maximum(m.jnt_range[joints,0],seed[qa]-.75);hi=np.minimum(m.jnt_range[joints,1],seed[qa]+.75)
            def residual(x):
                d.qpos[:]=seed;d.qpos[qa]=x;mujoco.mj_kinematics(m,d)
                angle=Rotation.from_matrix(orientation@d.xmat[foot].reshape(3,3).T).as_rotvec()
                delta=x-seed[qa]
                clearance=[max(.0001-mujoco.mj_geomDistance(m,d,g,h,.02,None),0.)*1000 for g,h in clearance_pairs]
                return np.r_[(d.xpos[foot]-target)*1000,angle*100,clearance,delta*.1,(delta-previous)*.5]
            def jacobian(x):
                columns=[]
                for j in range(len(x)):
                    left=x.copy();right=x.copy();left[j]=max(lo[j],x[j]-.001);right[j]=min(hi[j],x[j]+.001)
                    columns.append((residual(right)-residual(left))/(right[j]-left[j]))
                return np.column_stack(columns)
            # Straight/hyperextended knees have a second-order shortening direction.
            # Include a flexed initialization rather than trusting one local branch.
            flexed=seed[qa].copy()
            for k,j in enumerate(joints):
                name=m.joint(j).name
                if name==side+'_knee_joint':flexed[k]=max(.2,flexed[k]+.35)
                elif name in (side+'_hip_pitch_joint',side+'_ankle_pitch_joint'):flexed[k]-=.175
            fits=[least_squares(residual,np.clip(start,lo+1e-9,hi-1e-9),jac=jacobian,bounds=(lo,hi),max_nfev=100,
                                ftol=1e-9,xtol=1e-9,gtol=1e-9)
                  for start in (seed[qa]+previous,flexed)]
            fit=min(fits,key=lambda result:float(result.fun@result.fun))
            residual(fit.x);proposed[f,qa]=fit.x;previous=fit.x-seed[qa]
            reports.append(dict(side=side,frame=f,requested_shift_m=shift,position_error_m=float(np.linalg.norm(d.xpos[foot]-target)),success=bool(fit.success)))
    addresses=m.jnt_qposadr[changed];unchanged=np.ones(m.nq,dtype=bool);unchanged[addresses]=False
    if not np.array_equal(q[:,unchanged],proposed[:,unchanged]):raise ValueError('Non-leg changes')
    body=[];mc=int(m.body_mocapid[m.body('demo_object').id])
    for f,pose in enumerate(proposed):
        d.qpos[:]=pose;d.mocap_pos[mc]=objects['position'][f];d.mocap_quat[mc]=objects['quaternion_wxyz'][f]
        mujoco.mj_kinematics(m,d);body.append(d.xpos.copy())
    for key in ('foot_contact','orientation_errors_radians','fit_errors_m'):
        if key in values:values['inherited_'+key]=values.pop(key)
    values.update(qpos=proposed,joint_positions=proposed[:,7:],body_positions=np.asarray(body))
    if any(hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[str(p.resolve())] for p in inputs):raise ValueError('Inputs changed')
    a.destination.mkdir(parents=True,exist_ok=False)
    for name in ('scene.xml','object_motion.npz','human_parameters.npz','scene_parameters.json','retarget_receipt.json','hand_model.json','manual_path_edits.json','environment','bottle_parameters.json'):
        if (source/name).exists():(a.destination/name).symlink_to((source/name).resolve(),target_is_directory=(source/name).is_dir())
    np.savez(a.destination/'g1_motion.npz',**values)
    report=dict(candidate_only=True,accepted=False,input_sha256=hashes,
                output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
                changed_joint_names=[m.joint(j).name for j in changed],root_arms_object_track_unchanged=True,
                objective='Per-frame leg IK: fixed XY/orientation, vertical shift from minimum native/adjacent interpolated support gap; position*1000 orientation*100 hand/leg 100um clearance hinge*1000 joint delta*.1 previous delta*.5; +/-0.75rad within physical limits; continuity and flexed-knee initializations; 0.001rad finite-difference Jacobian',
                fits=reports,max_target_error_m=max(r['position_error_m'] for r in reports),
                limitations=['Support distance translated along room up is an initialization, not guaranteed clearance.',
                             'Requires registered-room audit, continuity checks and three-panel rendering.',
                             'No balance, load or dynamics certification.'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(report,indent=2))
    print('LEG_SUPPORT_COMPLETE',report['max_target_error_m'],flush=True)


if __name__=='__main__':main()
