"""Read-only local sensitivity of finger/object clearance at audited worst times.

This diagnostic writes no motion and does not certify a grasp or full sequence.
"""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from fit_demo_dreamcontrol_hands import kin
from demo_box_separation import stable_contacts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    paths = [a.source / n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz', 'dense_collision_audit.json')]
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    audit = json.loads(paths[3].read_text())
    times = sorted({(r['frame'], r['fraction']) for r in audit['worst_pairs'].values()})
    m = mujoco.MjModel.from_xml_path(str(paths[0])); d = mujoco.MjData(m)
    m.opt.disableflags = 0
    q = np.load(paths[1])['qpos']; objects = np.load(paths[2])
    obj = m.body('demo_object').id; mocap = int(m.body_mocapid[obj])
    if mocap < 0: raise ValueError('Expected tracked mocap object')
    joints = [j for j in range(m.njnt) if m.joint(j).name.startswith('right_hand_')
              and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    if not times or not joints: raise ValueError('Missing audit samples or articulated hand')
    velocity = np.zeros(m.nv); rows = []
    for frame, fraction in times:
        seed = q[frame].copy()
        if fraction:
            mujoco.mj_differentiatePos(m, velocity, 1., seed, q[frame+1])
            mujoco.mj_integratePos(m, seed, velocity, fraction)
        nxt = min(frame+1, len(q)-1)
        d.mocap_pos[mocap] = (1-fraction)*objects['position'][frame]+fraction*objects['position'][nxt]
        qa = objects['quaternion_wxyz'][frame]; qb = objects['quaternion_wxyz'][nxt]
        qb = qb if qa@qb >= 0 else -qb
        d.mocap_quat[mocap] = (1-fraction)*qa+fraction*qb
        d.mocap_quat[mocap] /= np.linalg.norm(d.mocap_quat[mocap])
        def measure(pose):
            d.qpos[:] = pose; kin(m,d)
            contacts = list(stable_contacts(m,d))
            depth=max((max(0.,-float(c.dist)) for c in contacts),default=0.)
            direct=max((max(0.,-mujoco.mj_geomDistance(m,d,int(c.geom1),int(c.geom2),.02,None)) for c in contacts),default=0.)
            return depth,direct
        baseline = measure(seed); trials = []
        for j in joints:
            address = int(m.jnt_qposadr[j])
            for delta in (-.1,-.05,.05,.1):
                pose = seed.copy(); pose[address] += delta
                if m.jnt_limited[j] and not m.jnt_range[j,0] <= pose[address] <= m.jnt_range[j,1]: continue
                contact,direct=measure(pose)
                trials.append(dict(joint=m.joint(j).name,delta_rad=delta,max_contact_penetration_m=contact,
                                   max_direct_penetration_m=direct))
        rows.append(dict(frame=frame,fraction=fraction,baseline_penetration_m=baseline[0],baseline_direct_penetration_m=baseline[1],
                         trials=sorted(trials,key=lambda r:r['max_contact_penetration_m'])))
        print('SENSITIVITY_SAMPLE',frame,fraction,flush=True)
    if any(hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[str(p.resolve())] for p in paths):
        raise ValueError('Input changed')
    result=dict(complete=True,motion_modified=False,input_sha256=hashes,samples=rows,
                limitations=['Only recorded worst times, not a full trajectory audit.',
                             'Existing collision filters; no force closure or task success assessment.',
                             'Independent joint perturbations are diagnostic, not a smooth motion candidate.'])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump(result,f,indent=2)


if __name__ == '__main__': main()
