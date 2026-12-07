"""Certified positive separation for convex collision-mesh / box pairs.

The six-variable convex QP uses millimeters for conditioning. A support-plane
lower bound independently checks its reported Euclidean distance. Zero means
overlap/touching, not a penetration-depth certificate.
"""
import numpy as np
import mujoco
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

_cache={}
_cache_model=None
def mesh_box_distance(m,d,g,h,limit=.001):
    global _cache_model
    if _cache_model is not m:
        _cache.clear();_cache_model=m
    assert m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and m.geom_type[h]==mujoco.mjtGeom.mjGEOM_BOX
    mesh=int(m.geom_dataid[g]);key=(id(m),mesh)
    if key not in _cache:
        first=int(m.mesh_vertadr[mesh]);count=int(m.mesh_vertnum[mesh])
        vertices=np.asarray(m.mesh_vert[first:first+count],dtype=float)*1000
        hull=ConvexHull(vertices)
        _cache[key]=(vertices[hull.vertices].copy(),hull.equations.copy())
    vertices,planes=_cache[key]
    rg=d.geom_xmat[g].reshape(3,3);rh=d.geom_xmat[h].reshape(3,3)
    transform=rh.T@rg;translation=rh.T@(d.geom_xpos[g]-d.geom_xpos[h])*1000
    v=vertices@transform.T+translation;size=m.geom_size[h]*1000
    aabb=np.maximum(np.maximum(v.min(0)-size,-size-v.max(0)),0)
    if np.linalg.norm(aabb)>=limit*1000:return limit,None
    A=planes[:,:3]@transform.T;b=-planes[:,3]+A@translation
    C=np.column_stack([A,np.zeros_like(A)])
    def objective(x):
        delta=x[:3]-x[3:];return .5*float(delta@delta),np.r_[delta,-delta]
    center=v.mean(0);initial=np.r_[center,np.clip(center,-size,size)]
    fit=minimize(objective,initial,jac=True,method='SLSQP',bounds=[(None,None)]*3+list(zip(-size,size)),constraints=[dict(type='ineq',fun=lambda x:b-C@x,jac=lambda x:-C)],options=dict(ftol=1e-20,maxiter=300))
    x=fit.x;delta=x[3:]-x[:3];gap=float(np.linalg.norm(delta))
    violation=max(float((A@x[:3]-b).max()),float((abs(x[3:])-size).max()))
    if violation>1e-5:raise ValueError('Convex distance QP violated geometry constraints')
    if gap<=1e-7:return 0.,None
    normal=delta/gap
    lower=-float(abs(normal)@size)-float((v@normal).max())
    if gap-lower>1e-4:raise ValueError(f'Convex distance failed support-plane bound: geoms={g,h}, gap_mm={gap}, lower_mm={lower}, status={fit.message}')
    if gap>=limit*1000:return limit,None
    points=np.stack([x[:3],x[3:]])/1000@rh.T+d.geom_xpos[h]
    return gap/1000,points
