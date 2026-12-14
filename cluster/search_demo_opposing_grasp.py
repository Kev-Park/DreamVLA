"""Bounded single-pose opposing-contact search; does not produce a trajectory."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from fit_demo_dreamcontrol_hands import kin
from demo_box_separation import stable_contacts
from demo_grasp_contacts import gravity_supported, wrench_contacts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    p.add_argument('--frame',type=int,required=True)
    a=p.parse_args();source=a.source.resolve()
    paths=[source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz')]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    m=mujoco.MjModel.from_xml_path(str(paths[0]));m.opt.disableflags=0;d=mujoco.MjData(m)
    seed=np.load(paths[1])['qpos'][a.frame];objects=np.load(paths[2]);obj=m.body('demo_object').id
    mc=int(m.body_mocapid[obj]);d.mocap_pos[mc]=objects['position'][a.frame];d.mocap_quat[mc]=objects['quaternion_wxyz'][a.frame]
    joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(tuple('right_'+s for s in ('shoulder_','elbow_','wrist_','hand_')))
            and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    qa=m.jnt_qposadr[joints]
    bounds=np.array([.8 if '_hand_' in m.joint(j).name else .5 for j in joints])
    lo=np.maximum(-bounds,m.jnt_range[joints,0]-seed[qa]);hi=np.minimum(bounds,m.jnt_range[joints,1]-seed[qa])
    hand=[g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith('right_hand_') and m.geom_contype[g]]
    object_geoms=np.flatnonzero((m.geom_bodyid==obj)&(m.geom_contype!=0))
    pairs=[(g,int(h)) for g in hand for h in object_geoms]
    groups={digit:[i for i,(g,h) in enumerate(pairs) if '_'+digit+'_' in m.body(int(m.geom_bodyid[g])).name]
            for digit in ('thumb','index','middle')}
    if not all(groups.values()):raise ValueError('Missing digit geometry')
    first=m.geom('fitted_bottle_frustum_0').id;last=m.geom('fitted_bottle_frustum_39').id
    arm=[g for g in range(m.ngeom) if m.geom_contype[g] and m.body(int(m.geom_bodyid[g])).name.startswith(
         tuple('right_'+s for s in ('shoulder_','elbow_','wrist_','hand_')))]
    def evaluate(x):
        d.qpos[:]=seed;d.qpos[qa]+=x;kin(m,d)
        axis=d.geom_xpos[last]-d.geom_xpos[first];axis/=np.linalg.norm(axis)
        center=(d.geom_xpos[last]+d.geom_xpos[first])/2
        gaps=np.array([mujoco.mj_geomDistance(m,d,g,h,.05,None) for g,h in pairs])
        directions=[];digit_gaps=[]
        for indices in groups.values():
            i=min(indices,key=lambda i:gaps[i]);g,h=pairs[i]
            radial=d.geom_xpos[g]-center;radial-=axis*(radial@axis)
            directions.append(radial/max(np.linalg.norm(radial),1e-9));digit_gaps.append(gaps[i])
        contacts={g:0. for g in arm}
        for c in stable_contacts(m,d):
            for g in (int(c.geom1),int(c.geom2)):
                if g in contacts:contacts[g]=max(contacts[g],-float(c.dist))
        opposition=np.array([directions[0]@directions[i] for i in (1,2)])
        return gaps,np.asarray(digit_gaps),opposition,np.asarray(list(contacts.values()))
    def residual(x):
        gaps,digits,opposition,contacts=evaluate(x)
        collision=np.maximum(.0001-gaps,0)*1000
        return np.r_[collision,contacts*1000,np.max(collision)*np.sqrt(len(collision)),
                     np.maximum(digits-.0002,0)*150,np.maximum(opposition+.5,0)*10,x*.2]
    def jacobian(x):
        columns=[]
        for j in range(len(x)):
            left=x.copy();right=x.copy();left[j]=max(lo[j],x[j]-.001);right[j]=min(hi[j],x[j]+.001)
            columns.append((residual(right)-residual(left))/(right[j]-left[j]))
        return np.column_stack(columns)
    rng=np.random.default_rng(20261214);starts=[np.zeros(len(joints))]
    starts.extend(rng.uniform(-1,1,len(joints))*bounds*.5 for _ in range(7))
    trials=[];poses=[]
    a.destination.mkdir(parents=True,exist_ok=False)
    for k,start in enumerate(starts):
        fit=least_squares(residual,np.clip(start,lo+.01*(hi-lo),hi-.01*(hi-lo)),jac=jacobian,
                          bounds=(lo,hi),max_nfev=80,ftol=1e-7,xtol=1e-7,gtol=1e-7)
        gaps,digits,opposition,contacts=evaluate(fit.x)
        try:
            supported=gravity_supported(m,d,obj);_,_,near=wrench_contacts(m,d,obj);diagnostic_error=None
        except ValueError as exc:
            supported=False;near=[];diagnostic_error=str(exc)
        pose=seed.copy();pose[qa]+=fit.x;poses.append(pose)
        row=dict(trial=k,solver_success=bool(fit.success),evaluations=fit.nfev,
                 max_hand_object_penetration_m=float(max(0,-gaps.min())),max_arm_contact_depth_m=float(contacts.max(initial=0)),
                 digit_gaps_m=dict(zip(groups,map(float,digits))),thumb_opposition_dots=opposition.tolist(),
                 gravity_feasible=bool(supported),near_contacts=len(near),diagnostic_error=diagnostic_error,
                 joint_offsets_rad=dict(zip([m.joint(j).name for j in joints],fit.x.tolist())))
        trials.append(row);print('GRASP_TRIAL',json.dumps(row),flush=True)
        (a.destination/'progress.json').write_text(json.dumps(dict(complete=False,trials=trials),indent=2))
    if any(hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[str(p)] for p in paths):raise ValueError('Inputs changed')
    np.savez(a.destination/'grasp_pose_candidates.npz',qpos=np.asarray(poses),source_frame=a.frame)
    (a.destination/'report.json').write_text(json.dumps(dict(complete=True,candidate_only=True,accepted=False,
        input_sha256=hashes,source_frame=a.frame,trials=trials,
        limitations=['Single pose search, not a trajectory; no output is selected automatically.',
                     'Opposition uses digit collider directions as a search surrogate; static wrench diagnostic is checked separately.',
                     'Full collision, temporal, source-alignment and video review required before use.']),indent=2))


if __name__=='__main__':main()
