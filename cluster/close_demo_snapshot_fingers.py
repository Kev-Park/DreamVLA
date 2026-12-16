"""Tighten a shared bottle grasp without changing wrists, body, object or scene."""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import minimize
from demo_box_separation import stable_contacts
from fit_demo_dreamcontrol_hands import kin


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','snapshot','destination'):p.add_argument(name,type=Path)
    a=p.parse_args();paths=[a.source/n for n in ('scene.xml','object_motion.npz')]+[a.snapshot,Path(__file__)]
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m)
    m.opt.disableflags=0;m.opt.ccd_tolerance=1e-10;m.opt.ccd_iterations=200
    m.geom_margin[:]=np.maximum(m.geom_margin,.006);m.pair_margin[:]=np.maximum(m.pair_margin,.006)
    z=np.load(a.snapshot);poses=z['qpos'].copy();frames=z['frames'];q=poses[-1].copy();f=int(frames[-1]);o=np.load(paths[1])
    oid=m.body('demo_object').id;mc=m.body_mocapid[oid];d.mocap_pos[mc]=o['position'][f];d.mocap_quat[mc]=o['quaternion_wxyz'][f]
    joints=[j for j in range(m.njnt) if m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE and m.joint(j).name.startswith('right_hand_')]
    assert len(joints)==7;adr=m.jnt_qposadr[joints]
    assert np.allclose(poses[:,adr],q[adr],atol=1e-9,rtol=0)
    movable={g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith('right_hand_')}
    def state(x):
        d.qpos[:]=q;d.qpos[adr]+=x;kin(m,d);gaps={}
        for c in stable_contacts(m,d):
            pair=tuple(sorted((int(c.geom1),int(c.geom2))))
            if any(g in movable for g in pair):gaps[pair]=min(gaps.get(pair,np.inf),float(c.dist))
        finger_gaps=[]
        for name in ('right_hand_thumb_','right_hand_middle_'):
            finger_gaps.append(min([v for pair,v in gaps.items() if oid in m.geom_bodyid[list(pair)] and any(m.body(int(m.geom_bodyid[g])).name.startswith(name) for g in pair)]+[.006]))
        return gaps,np.array(finger_gaps)
    lo=np.maximum(-np.radians(3),m.jnt_range[joints,0]-q[adr]);hi=np.minimum(np.radians(3),m.jnt_range[joints,1]-q[adr])
    x=np.zeros(7);known=set(state(x)[0]);rounds=[];passed=False
    for iteration in range(5):
        pairs=sorted(known)
        def constraints(x):
            gaps,distances=state(x)
            return np.r_[[gaps.get(pair,.006)-.000025 for pair in pairs],.000075-distances]*1000
        fit=minimize(lambda x:float(x@x),x,method='SLSQP',bounds=list(zip(lo,hi)),constraints=[dict(type='ineq',fun=constraints)],options=dict(maxiter=120,ftol=1e-12,eps=1e-7))
        x=fit.x;gaps,distances=state(x);known.update(gaps)
        minimum=min(gaps.values(),default=.006)
        passed=minimum>=.000025-1e-8 and max(distances)<=.000075+1e-8
        rounds.append(dict(iteration=iteration,solver_success=bool(fit.success),minimum_gap_m=minimum,thumb_middle_gap_m=distances.tolist(),passes=bool(passed)))
        print(json.dumps(rounds[-1]),flush=True)
        if passed:break
    for path,digest in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    a.destination.mkdir(parents=True,exist_ok=False)
    poses[:,adr]+=x
    np.savez(a.destination/'diagnostic_snapshot.npz',qpos=poses,frames=frames)
    report=dict(passes=bool(passed),accepted_trajectory=False,shared_joint_changes_rad=dict(zip([m.joint(j).name for j in joints],map(float,x))),
                target_contact_band_m=[.000025,.000075],rounds=rounds,input_sha256=hashes,
                wrist_body_object_scene_unchanged=True,pending=['Independent all-anchor collisions and right-hand support','Detailed-room checks','Full-motion audits and video'])
    (a.destination/'finger_closure.json').write_text(json.dumps(report,indent=2))
    if not passed:raise RuntimeError('Finger closure failed; snapshot must not be promoted')


if __name__=='__main__':main()
