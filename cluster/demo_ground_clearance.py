"""One-sided ground clearance for existing collision solids; no geometry edits."""
import mujoco,numpy as np
from scipy.spatial import ConvexHull,QhullError
_HULL_VERTICES={}

def lowest_point(model,data,g):
    R=data.geom_xmat[g].reshape(3,3);center=data.geom_xpos[g];size=model.geom_size[g];kind=model.geom_type[g]
    if kind==mujoco.mjtGeom.mjGEOM_MESH:
        mesh=int(model.geom_dataid[g]);key=(id(model),mesh)
        if key not in _HULL_VERTICES:
            start=model.mesh_vertadr[mesh];vertices=model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
            # Support extrema are identical on a point set and its convex hull.
            try:_HULL_VERTICES[key]=vertices[ConvexHull(vertices).vertices]
            except QhullError:_HULL_VERTICES[key]=vertices
        v=_HULL_VERTICES[key];local=v[np.argmin(v@R[2])]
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


def near_ground_points(model,data,g,height):
    """All active polyhedral support vertices, not one switching minimum.

    Flat soles have several equally low vertices. A single argmin produces
    discontinuous residual derivatives as the foot rotates through horizontal.
    Keeping every vertex below the clearance plane preserves the same feasible
    region while giving each active inequality its own smooth point Jacobian.
    """
    kind=model.geom_type[g]
    if kind==mujoco.mjtGeom.mjGEOM_MESH:
        lowest_point(model,data,g)  # Populate the cached convex-hull vertices.
        local=_HULL_VERTICES[(id(model),int(model.geom_dataid[g]))]
    elif kind==mujoco.mjtGeom.mjGEOM_BOX:
        local=(np.indices((2,2,2)).reshape(3,-1).T*2-1)*model.geom_size[g]
    else:
        point=lowest_point(model,data,g)
        return point[None] if point[2]<height else np.empty((0,3))
    points=local@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
    return points[points[:,2]<height]
