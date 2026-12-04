"""One-sided ground clearance for existing collision solids; no geometry edits."""
import mujoco,numpy as np

def lowest_point(model,data,g):
    R=data.geom_xmat[g].reshape(3,3);center=data.geom_xpos[g];size=model.geom_size[g];kind=model.geom_type[g]
    if kind==mujoco.mjtGeom.mjGEOM_MESH:
        mesh=model.geom_dataid[g];start=model.mesh_vertadr[mesh];v=model.mesh_vert[start:start+model.mesh_vertnum[mesh]];local=v[np.argmin(v@R[2])]
    elif kind==mujoco.mjtGeom.mjGEOM_BOX:local=-np.sign(R[2])*size
    elif kind==mujoco.mjtGeom.mjGEOM_SPHERE:return center-np.array([0,0,size[0]])
    elif kind==mujoco.mjtGeom.mjGEOM_CAPSULE:return center-R[:,2]*np.sign(R[2,2])*size[1]-np.array([0,0,size[0]])
    elif kind==mujoco.mjtGeom.mjGEOM_CYLINDER:
        radial=R[2,:2];local=np.r_[-size[0]*radial/max(np.linalg.norm(radial),1e-12),-np.sign(R[2,2])*size[1]]
    else:raise ValueError(f'Unsupported robot collision type {kind}')
    return center+R@local

def ground_height(model,data):
    values=[]
    for name in ['collision_floor','v6_floor_slab']:
        g=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name)
        if g<0:continue
        values.append(float(data.geom_xpos[g,2]+(np.abs(data.geom_xmat[g].reshape(3,3)[2])@model.geom_size[g] if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX else 0)))
    return max(values)
