"""Identify actual contact pairs at and between a preserved failed frame."""
import argparse,json
from pathlib import Path
import numpy as np
import mujoco
from fit_demo_dreamcontrol_hands import kin
p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args();s=np.load(a.folder/'repair_failed_frame.npz');q=s['qpos'];f=int(s['failed_frame']);o=np.load(a.folder/'object_motion.npz');m=mujoco.MjModel.from_xml_path(str(a.folder/'scene.xml'));m.opt.disableflags=0;d=mujoco.MjData(m);v=np.zeros(m.nv);mujoco.mj_differentiatePos(m,v,1,q[f-1],q[f])
for fraction in [0,.25,.5,.75,1]:
 d.qpos[:]=q[f-1];mujoco.mj_integratePos(m,d.qpos,v,fraction);d.mocap_pos[0]=(1-fraction)*o['position'][f-1]+fraction*o['position'][f];d.mocap_quat[0]=o['quaternion_wxyz'][f];kin(m,d);rows=[]
 for c in d.contact:
  if c.dist>=0:continue
  names=[dict(geom=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g),body=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g]))) for g in [c.geom1,c.geom2]];rows.append(dict(depth_m=-float(c.dist),pair=names))
 print(json.dumps(dict(frame=f,fraction=fraction,root=d.qpos[:3].tolist(),contacts=sorted(rows,key=lambda x:-x['depth_m'])[:10])),flush=True)
