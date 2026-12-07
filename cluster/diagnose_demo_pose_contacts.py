"""Report actual remaining penetration pairs at a failed pose and its join."""
import argparse,json
from pathlib import Path
import numpy as np,mujoco
from demo_box_separation import stable_contacts
from fit_demo_dreamcontrol_hands import belongs,kin
p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--frame',type=int,required=True);a=p.parse_args();f=a.frame
m=mujoco.MjModel.from_xml_path(str(a.folder/'scene.xml'));m.opt.disableflags=0;m.geom_margin[:]=.008;m.pair_margin[:]=.008;d=mujoco.MjData(m)
archive=a.folder/'repair_failed_frame.npz';q=np.load(archive if archive.exists() else a.folder/'g1_motion.npz')['qpos'];o=np.load(a.folder/'object_motion.npz');pelvis=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'pelvis')
velocity=np.zeros(m.nv);mujoco.mj_differentiatePos(m,velocity,1.,q[max(0,f-1)],q[f]);rows=[]
for t in [.25,.5,.75,1.]:
 d.qpos[:]=q[max(0,f-1)];mujoco.mj_integratePos(m,d.qpos,velocity,t)
 d.mocap_pos[0]=(1-t)*o['position'][max(0,f-1)]+t*o['position'][f]
 qa=o['quaternion_wxyz'][max(0,f-1)];qb=o['quaternion_wxyz'][f];qb=qb if qa@qb>=0 else -qb;d.mocap_quat[0]=(1-t)*qa+t*qb;d.mocap_quat[0]/=np.linalg.norm(d.mocap_quat[0]);kin(m,d)
 for contact in stable_contacts(m,d):
  if contact.dist>=-1e-8 or not any(belongs(m,int(m.geom_bodyid[g]),pelvis) for g in [contact.geom1,contact.geom2]):continue
  rows.append(dict(fraction=t,distance_m=float(contact.dist),geoms=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(g)) for g in [contact.geom1,contact.geom2]],bodies=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])) for g in [contact.geom1,contact.geom2]],normal=np.asarray(contact.frame[:3]).tolist(),position=np.asarray(contact.pos).tolist()))
geometry={}
for row in rows:
 for name in row['geoms']:
  g=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,name)
  geometry[name]=dict(center=d.geom_xpos[g].tolist(),rotation=d.geom_xmat[g].reshape(3,3).tolist(),size=m.geom_size[g].tolist())
report=dict(frame=f,contacts=rows,geometry=geometry,object_position=o['position'][f].tolist());(a.folder/f'contact_diagnosis_{f:04d}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
