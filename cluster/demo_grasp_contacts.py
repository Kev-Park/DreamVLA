"""Shared near-contact wrench geometry for grasp search and its audit."""
import mujoco
import numpy as np
from demo_convex_mesh_box_distance import mesh_box_distance

def gravity_supported(m,d,oid):
 from scipy.optimize import linprog
 columns,sides,_=wrench_contacts(m,d,oid)
 if not columns:return False
 W=np.array(columns).T;hand_bounds=np.array([[float(s==side) for s in sides] for side in [0,1]])
 result=linprog(np.ones(len(columns)),A_ub=hand_bounds,b_ub=[50.,50.],A_eq=W,b_eq=np.r_[-m.body_mass[oid]*m.opt.gravity,[0.,0.,0.]],bounds=(0,None),method='highs')
 return bool(result.success)

def wrench_contacts(m,d,oid):
 obj=np.flatnonzero((m.geom_bodyid==oid)&(m.geom_contype!=0));columns=[];sides=[];contacts=[]
 hulls={}
 def surface(point,h):
  rotation=d.geom_xmat[h].reshape(3,3);x=rotation.T@(point-d.geom_xpos[h]);size=m.geom_size[h]
  if m.geom_type[h]==mujoco.mjtGeom.mjGEOM_BOX:
   delta=x-np.clip(x,-size,size);outside=np.linalg.norm(delta)
   if outside>1e-10:normal=delta/outside;distance=outside
   else:
    axis=int(np.argmin(size-np.abs(x)));normal=np.zeros(3);normal[axis]=1 if x[axis]>=0 else -1;distance=abs(x[axis])-size[axis]
  elif m.geom_type[h]==mujoco.mjtGeom.mjGEOM_CYLINDER:
   radius=np.linalg.norm(x[:2]);radial=radius-size[0];cap=abs(x[2])-size[1]
   if radial>=cap:normal=np.r_[x[:2]/max(radius,1e-12),0.];distance=radial
   else:normal=np.array([0.,0.,1. if x[2]>=0 else -1.]);distance=cap
  elif m.geom_type[h]==mujoco.mjtGeom.mjGEOM_MESH:
   # MuJoCo mesh colliders are convex hulls. Its stored vertices and geom
   # transform share the compiled local frame, including mesh recentering.
   # Plane residuals identify whether a distance-query endpoint is on that
   # collider; they are not used as a substitute for mj_geomDistance.
   mesh=int(m.geom_dataid[h])
   if mesh not in hulls:
    from scipy.spatial import ConvexHull
    start=int(m.mesh_vertadr[mesh]);count=int(m.mesh_vertnum[mesh])
    hulls[mesh]=ConvexHull(np.asarray(m.mesh_vert[start:start+count],dtype=float)).equations
   planes=hulls[mesh];signed=planes[:,:3]@x+planes[:,3];face=int(np.argmax(signed))
   normal=planes[face,:3];distance=float(signed[face])
  else:raise ValueError('Static grasp diagnostic requires box/cylinder/convex-mesh object geometry')
  return float(distance),rotation@normal
 for g in range(m.ngeom):
  name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])) or ''
  if not ('_hand_' in name and m.geom_contype[g]):continue
  for h in obj:
   points=np.zeros(6)
   if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and m.geom_type[h]==mujoco.mjtGeom.mjGEOM_BOX:
    gap,closest=mesh_box_distance(m,d,g,int(h))
    if closest is not None:points[:]=closest.ravel()
   else:gap=float(mujoco.mj_geomDistance(m,d,g,int(h),.001,points))
   if not 0<gap<.001:continue
   # mj_geomDistance returns the segment geom1 -> geom2. At a box edge,
   # choosing the closest face by roundoff produces arbitrary wrench normals.
   # The separating segment gives the actual inward object force direction.
   # This installed native mesh/primitive collider reverses the documented
   # endpoint order. Identify the object endpoint geometrically, then orient
   # the separation segment toward it; never infer a box face normal.
   residuals=[abs(surface(point,h)[0]) for point in points.reshape(2,3)]
   endpoint=int(np.argmin(residuals));point=points.reshape(2,3)[endpoint].copy()
   segment=point-points.reshape(2,3)[1-endpoint];length=float(np.linalg.norm(segment))
   if not np.isfinite(length) or length<=1e-12 or abs(length-gap)>1e-6:
    raise ValueError('Invalid closest-point segment for grasp diagnostic')
   normal=segment/length;surface_residual=abs(surface(point,h)[0])
   if surface_residual>1e-6:raise ValueError('Closest-point endpoint is not on object surface')
   # A fitted object can comprise joined convex sections. A section's cap or
   # face inside another section is not an exposed contact surface of the
   # assembled object. Verify the separating direction against the whole union
   # before admitting a friction cone; individual-hull endpoint checks alone
   # do not establish this.
   outward=point-normal*1e-5;inward=point+normal*1e-5
   if any(surface(outward,int(part))[0]<-1e-8 for part in obj):continue
   if not any(surface(inward,int(part))[0]<=1e-8 for part in obj):continue
   t=np.cross(normal,[0,0,1] if abs(normal[2])<.9 else [1,0,0]);t/=np.linalg.norm(t);u=np.cross(normal,t)
   mu=min(.5,float(m.geom_friction[g,0]),float(m.geom_friction[h,0]));side=0 if name.startswith('left_') else 1
   for tangent in [t,-t,u,-u]:
    force=normal+mu*tangent;columns.append(np.r_[force,np.cross(point-d.xipos[oid],force)]);sides.append(side)
   contacts.append(dict(robot_geom=name,object_geom=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(h)),gap_m=gap,object_point=point.tolist(),force_normal=normal.tolist(),surface_residual_m=surface_residual,normal_method='union_exterior_verified_closest_point_segment',object_endpoint=endpoint))
 return columns,sides,contacts
