"""Measure rigid held-hand clearance to an apron face over an object path."""
import argparse,json,itertools
from pathlib import Path
import numpy as np,mujoco
from fit_demo_dreamcontrol_hands import belongs,kin
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--grasp-frame',type=int,required=True);p.add_argument('--start-frame',type=int,required=True);p.add_argument('--apron',required=True);a=p.parse_args()
m=mujoco.MjModel.from_xml_path(str(a.folder/'scene.xml'));d=mujoco.MjData(m);q=np.load(a.folder/'g1_motion.npz')['qpos'];o=np.load(a.folder/'object_motion.npz');f=a.grasp_frame
d.qpos[:]=q[f];d.mocap_pos[0]=o['position'][f];d.mocap_quat[0]=o['quaternion_wxyz'][f];kin(m,d)
wrist=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'right_wrist_yaw_link');g=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,a.apron)
if g<0 or m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_BOX:raise ValueError('Missing box apron')
R=d.geom_xmat[g].reshape(3,3);axis=int(np.argmin(m.geom_size[g,:2]));normal=R[:,axis];sign=1 if (o['position'][f]-d.geom_xpos[g])@normal>=0 else -1;normal*=sign
plane=float(d.geom_xpos[g]@normal+m.geom_size[g,axis]);bottom=d.geom_xpos[g,2]-m.geom_size[g,2];top=d.geom_xpos[g,2]+m.geom_size[g,2]
points=[]
for i in range(m.ngeom):
 if not m.geom_contype[i] or not belongs(m,int(m.geom_bodyid[i]),wrist):continue
 if m.geom_type[i]==mujoco.mjtGeom.mjGEOM_MESH:
  mesh=m.geom_dataid[i];start=m.mesh_vertadr[mesh];v=m.mesh_vert[start:start+m.mesh_vertnum[mesh]]
 elif m.geom_type[i]==mujoco.mjtGeom.mjGEOM_BOX:v=np.array(list(itertools.product([-1,1],repeat=3)))*m.geom_size[i]
 else:v=np.array(list(itertools.product([-1,1],repeat=3)))*m.geom_rbound[i]
 points.append(v@d.geom_xmat[i].reshape(3,3).T+d.geom_xpos[i])
object_R=Rotation.from_quat(o['quaternion_wxyz'][f,[1,2,3,0]]).as_matrix();local=(np.concatenate(points)-o['position'][f])@object_R;rows=[]
for frame in range(a.start_frame,len(q)):
 R=Rotation.from_quat(o['quaternion_wxyz'][frame,[1,2,3,0]]).as_matrix();v=local@R.T+o['position'][frame]
 overlap=bool(v[:,2].max()>bottom and v[:,2].min()<top)
 required=max(0.,plane+.002-float((v@normal).min())) if overlap else 0.
 rows.append(dict(frame=frame,required_outward_translation_m=required,vertical_overlap=overlap))
report=dict(grasp_frame=f,apron=a.apron,outward_normal=normal.tolist(),maximum_required_m=max(x['required_outward_translation_m'] for x in rows),frames=rows,scope='Conservative rigid hand mesh halfspace clearance, not a whole-body feasibility certificate')
(a.folder/'held_hand_apron_clearance.json').write_text(json.dumps(report,indent=2));print(json.dumps({**report,'frames':sorted(rows,key=lambda x:x['required_outward_translation_m'],reverse=True)[:12]}),flush=True)
