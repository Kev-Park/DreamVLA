"""Compare collision query precision on identical poses, geometry and filters."""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from demo_box_separation import stable_contacts
from fit_demo_dreamcontrol_hands import kin, belongs

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
p.add_argument('--frame',required=True,type=int)
a=p.parse_args();src=a.source.resolve()
q=np.load(src/'g1_motion.npz')['qpos'];o=np.load(src/'object_motion.npz');rows=[]
for tolerance in [1e-6,1e-8,1e-10]:
    for expanded in [False,True]:
        m=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));m.opt.disableflags=0
        m.opt.ccd_tolerance=tolerance;m.opt.ccd_iterations=200
        if expanded:m.geom_margin[:]=.008;m.pair_margin[:]=.008
        d=mujoco.MjData(m);vel=np.zeros(m.nv)
        pelvis=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'pelvis')
        obj=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object')
        robot=[belongs(m,int(b),pelvis) for b in m.geom_bodyid]
        for fraction in [0,.25,.5,.75,1.]:
            f=a.frame;d.qpos[:]=q[f]
            mujoco.mj_differentiatePos(m,vel,1.,q[f],q[f+1]);mujoco.mj_integratePos(m,d.qpos,vel,fraction)
            d.mocap_pos[0]=(1-fraction)*o['position'][f]+fraction*o['position'][f+1]
            qa=o['quaternion_wxyz'][f];qb=o['quaternion_wxyz'][f+1];qb=qb if qa@qb>=0 else -qb
            d.mocap_quat[0]=(1-fraction)*qa+fraction*qb;d.mocap_quat[0]/=np.linalg.norm(d.mocap_quat[0]);kin(m,d)
            contacts=[]
            for c in stable_contacts(m,d):
                if not (robot[c.geom1] or robot[c.geom2] or obj in [m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]]):continue
                contacts.append(dict(distance_m=float(c.dist),pair=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) for g in [c.geom1,c.geom2]]))
            contacts.sort(key=lambda c:c['distance_m'])
            rows.append(dict(tolerance=tolerance,expanded_detection_margin=expanded,fraction=fraction,deepest=contacts[:3]))
receipt=dict(diagnostic_only=True,source=str(src),frame=a.frame,rows=rows,
    input_sha256={n:hashlib.sha256((src/n).read_bytes()).hexdigest() for n in ['scene.xml','g1_motion.npz','object_motion.npz']},
    limitation='Numerical sensitivity study; does not certify the complete sequence or change acceptance criteria.')
a.destination.parent.mkdir(parents=True,exist_ok=True);a.destination.write_text(json.dumps(receipt,indent=2))
for tol in [1e-6,1e-8,1e-10]:
    for expanded in [False,True]:
        values=[c['distance_m'] for r in rows if r['tolerance']==tol and r['expanded_detection_margin']==expanded for c in r['deepest']]
        print('PRECISION',tol,expanded,min(values),flush=True)
