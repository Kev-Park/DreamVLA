"""Reproduce discontinuous mesh/box contact distances without changing assets."""
import argparse,json
from pathlib import Path
import mujoco,numpy as np
from fit_demo_dreamcontrol_hands import kin
from demo_box_separation import box_separation

p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--frame',type=int,required=True);a=p.parse_args()
m=mujoco.MjModel.from_xml_path(str(a.folder/'scene.xml'));d=mujoco.MjData(m)
q=np.load(a.folder/'g1_motion.npz')['qpos'][a.frame];o=np.load(a.folder/'object_motion.npz')
d.mocap_pos[0]=o['position'][a.frame];d.mocap_quat[0]=o['quaternion_wxyz'][a.frame]
g=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'dc_geom_110')
b=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'v6_table_apron_backing_1_-1')
assert m.geom_type[b]==mujoco.mjtGeom.mjGEOM_BOX
if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
 mesh=m.geom_dataid[g];vertices=m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh]+m.mesh_vertnum[mesh]]
elif m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
 vertices=(np.indices((2,2,2)).reshape(3,-1).T*2-1)*m.geom_size[g]
else:raise ValueError('Probe requires polyhedral first geometry')
rows=[]
for backend,flags,tolerance,iterations in [('native_default',0,m.opt.ccd_tolerance,m.opt.ccd_iterations),('native_precise',0,1e-10,1000),('libccd',int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD),1e-10,1000)]:
 m.opt.disableflags=flags;m.opt.ccd_tolerance=tolerance;m.opt.ccd_iterations=iterations;m.geom_margin[:]=.008;m.pair_margin[:]=.008
 for axis in [3,4,5]:
  for sign in [-1,0,1]:
   d.qpos[:]=q;v=np.zeros(m.nv);v[axis]=sign*1e-6;mujoco.mj_integratePos(m,d.qpos,v,1);kin(m,d)
   local=(vertices@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]-d.geom_xpos[b])@d.geom_xmat[b].reshape(3,3)
   # Positive projection gap on ANY box axis is an exact separation witness,
   # including for the convex hull used by MuJoCo. Negative is inconclusive.
   separation=float(np.max(np.maximum(local.min(0)-m.geom_size[b],-m.geom_size[b]-local.max(0))))
   contacts=[float(c.dist) for c in d.contact if set([c.geom1,c.geom2])==set([g,b])]
   sat=box_separation(d.geom_xpos[g],d.geom_xmat[g].reshape(3,3),m.geom_size[g],d.geom_xpos[b],d.geom_xmat[b].reshape(3,3),m.geom_size[b])[0] if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX else None
   rows.append(dict(backend=backend,axis=axis,perturbation_rad=sign*1e-6,contact_distances=contacts,box_axis_separation_lower_bound_m=separation,full_box_sat_gap_m=sat))
report=dict(mujoco_version=mujoco.__version__,frame=a.frame,rows=rows,geometry_modified=False)
(a.folder/'collision_backend_probe.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
