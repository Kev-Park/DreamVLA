"""Numerically check the fitting collision term at a measured bad pose.

Isolates collision derivatives from the much larger image/posture objective.
Never changes a trajectory or accepts a candidate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from demo_box_separation import stable_contacts
from fit_demo_dreamcontrol_hands import kin


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    p.add_argument('--frame',type=int,required=True);a=p.parse_args()
    paths=[a.source/name for name in ('scene.xml','g1_motion.npz','object_motion.npz')]
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m)
    m.opt.disableflags=0;m.opt.ccd_tolerance=1e-10;m.opt.ccd_iterations=200
    m.geom_margin[:]=np.maximum(m.geom_margin,.002);m.pair_margin[:]=np.maximum(m.pair_margin,.002)
    pose=np.load(paths[1])['qpos'][a.frame];obj=np.load(paths[2]);oid=m.body('demo_object').id;mc=m.body_mocapid[oid]
    d.mocap_pos[mc]=obj['position'][a.frame];d.mocap_quat[mc]=obj['quaternion_wxyz'][a.frame]
    joints=[j for j in range(m.njnt) if m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE and m.joint(j).name.startswith(('right_shoulder_','right_elbow_','right_wrist_','right_hand_'))]
    adr=m.jnt_qposadr[joints];dofs=m.jnt_dofadr[joints];ja=np.zeros((3,m.nv));jb=ja.copy()
    def objective(q):
        d.qpos[:]=q;kin(m,d);pairs={}
        for c in stable_contacts(m,d):
            key=tuple(sorted((int(c.geom1),int(c.geom2))))
            if key not in pairs or c.dist<pairs[key].dist:pairs[key]=c
        cost=0.;gradient=np.zeros(len(joints));rows=[]
        for c in pairs.values():
            b1,b2=map(int,m.geom_bodyid[[c.geom1,c.geom2]])
            is_hand_object=oid in (b1,b2) and any('hand_' in m.body(b).name for b in (b1,b2))
            gap=(.00002 if is_hand_object else .0015)-float(c.dist)
            if gap<=0:continue
            normal=np.asarray(c.frame[:3])
            p1=getattr(c,'point1',c.pos-normal*float(c.dist)/2)
            p2=getattr(c,'point2',c.pos+normal*float(c.dist)/2)
            mujoco.mj_jac(m,d,ja,None,p1,b1);mujoco.mj_jac(m,d,jb,None,p2,b2)
            cost+=1e8*gap*gap;gradient-=2e8*gap*(normal@(jb-ja)[:,dofs])
            rows.append(dict(bodies=[m.body(b1).name,m.body(b2).name],depth_m=-float(c.dist)))
        return cost,gradient,rows
    value,gradient,contacts=objective(pose);checks=[]
    for epsilon in (1e-5,1e-6):
        for i,j in enumerate(joints):
            plus=pose.copy();minus=pose.copy();plus[adr[i]]+=epsilon;minus[adr[i]]-=epsilon
            numerical=(objective(plus)[0]-objective(minus)[0])/(2*epsilon)
            checks.append(dict(joint=m.joint(j).name,epsilon_rad=epsilon,analytic=float(gradient[i]),numerical=numerical,
                               relative_error=abs(gradient[i]-numerical)/max(1.,abs(gradient[i]),abs(numerical))))
    for path,digest in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    report=dict(complete=True,motion_modified=False,frame=a.frame,input_sha256=hashes,cost=value,contacts=contacts,checks=checks,
                maximum_relative_error=max(float(x['relative_error']) for x in checks),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                scope='Native source-scene collision term only; contact changes can make local derivatives nonsmooth.')
    a.destination.mkdir(parents=True,exist_ok=False)
    (a.destination/'contact_gradient.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:report[k] for k in ['frame','cost','maximum_relative_error']}))


if __name__=='__main__':main()
