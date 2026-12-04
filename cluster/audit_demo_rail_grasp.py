"""Independent sampled-solid check of the isolated crate-rim grasp."""
from pathlib import Path
import sys
import itertools
import json
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from fit_demo_dreamcontrol_hands import kin,write

b=(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'kevin/eval_videos/demo_dreamcontrol_grasp')
best=json.loads((b/'rail_enclosure_axisz.json').read_text())['best']
m=mujoco.MjModel.from_xml_path(str(b/'canonical_rail_hand_scene.xml'));m.opt.disableflags=0;d=mujoco.MjData(m)
d.qpos[:7]=[0,0,0,1,0,0,0];d.qpos[7:]=best['finger_qpos'];d.mocap_pos[0]=best['object_center_in_wrist'];d.mocap_quat[0]=[1,0,0,0];kin(m,d)
rail=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'crate_rim');size=m.geom_size[rail]
points=np.array(list(itertools.product(np.linspace(-size[0],size[0],7),np.linspace(-size[1],size[1],7),np.linspace(-size[2],size[2],81))))+d.geom_xpos[rail]
worst={}
for g in range(m.ngeom):
    if not m.geom_contype[g] or g==rail or m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH:continue
    mesh=m.geom_dataid[g];start=m.mesh_vertadr[mesh];count=m.mesh_vertnum[mesh];vertices=m.mesh_vert[start:start+count];hull=ConvexHull(vertices)
    local=(points-d.geom_xpos[g])@d.geom_xmat[g].reshape(3,3);planes=local@hull.equations[:,:3].T+hull.equations[:,3]
    depth=max(0.,-float(planes.max(1).min()))
    world=vertices@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g];z=np.abs(world-d.geom_xpos[rail])-size
    distance=np.linalg.norm(np.maximum(z,0),axis=1)+np.minimum(z.max(1),0);depth=max(depth,-float(distance.min()))
    if depth>.00005:worst[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g)]=depth
report=dict(sampled_solid_penetrations_m=worst,max_penetration_m=max(worst.values(),default=0.),mujoco_contacts=[dict(geom1=int(c.geom1),geom2=int(c.geom2),distance=float(c.dist)) for c in d.contact],scope='Rail volume grid and hand collision-hull vertices; separate from MuJoCo distance API, no force-closure certificate')
write(b/'rail_enclosure_solid_audit.json',report);print(json.dumps(report),flush=True)
