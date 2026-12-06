"""Bounded static wrench feasibility from near-contact finger/object geometry.

Diagnostic only: geometric proximity is not physical contact, and static force
feasibility does not certify dynamics, force control, or a complete trajectory.
"""
import argparse,json
from pathlib import Path
import mujoco,numpy as np
from scipy.optimize import linprog
from fit_demo_dreamcontrol_hands import kin
p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--frame',type=int,required=True);p.add_argument('--motion-file',type=Path);a=p.parse_args()
m=mujoco.MjModel.from_xml_path(str(a.folder/'scene.xml'));d=mujoco.MjData(m)
motion=np.load(a.motion_file or a.folder/'g1_motion.npz');o=np.load(a.folder/'object_motion.npz');d.qpos[:]=motion['qpos'][a.frame];d.mocap_pos[0]=o['position'][a.frame];d.mocap_quat[0]=o['quaternion_wxyz'][a.frame];kin(m,d)
oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object');obj=np.flatnonzero((m.geom_bodyid==oid)&(m.geom_contype!=0));columns=[];sides=[];contacts=[]
def object_surface(point,h):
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
    else:raise ValueError('Static grasp diagnostic requires box/cylinder object geometry')
    return float(abs(distance)),rotation@normal
for g in range(m.ngeom):
    name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])) or ''
    if not ('_hand_' in name and m.geom_contype[g]):continue
    for h in obj:
        points=np.zeros(6);gap=float(mujoco.mj_geomDistance(m,d,g,int(h),.001,points))
        if not 0 < gap < .001:continue
        # Native convex dispatch can return endpoints in internal type order,
        # unchanged when call arguments are reversed. Identify the object
        # endpoint by its surface and use its inward analytic force normal.
        surface=[object_surface(point,h) for point in [points[:3],points[3:]]]
        endpoint=int(np.argmin([s[0] for s in surface]));object_point=points.reshape(2,3)[endpoint];normal=-surface[endpoint][1]
        t=np.cross(normal,[0,0,1] if abs(normal[2])<.9 else [1,0,0]);t/=np.linalg.norm(t);u=np.cross(normal,t)
        mu=min(.5,float(m.geom_friction[g,0]),float(m.geom_friction[h,0]))
        side=0 if name.startswith('left_') else 1
        for tangent in [t,-t,u,-u]:
            force=normal+mu*tangent;columns.append(np.r_[force,np.cross(object_point-d.xipos[oid],force)]);sides.append(side)
        contacts.append(dict(robot_geom=name,object_geom=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(h)),gap_m=gap,object_point=object_point.tolist(),force_normal=normal.tolist(),surface_residual_m=surface[endpoint][0]))
mass=float(m.body_mass[oid]);desired=np.r_[-mass*m.opt.gravity,[0.,0.,0.]];trials=[];supported_mass=None
if columns:
    W=np.array(columns).T;hand_bounds=np.array([[float(s==side) for s in sides] for side in [0,1]])
    # Isolate grasp geometry from the assumed object mass. Maximize support
    # against gravity while requiring zero lateral force and zero moment.
    gravity_norm=float(np.linalg.norm(m.opt.gravity));up=-m.opt.gravity/gravity_norm
    lateral=np.eye(3)-np.outer(up,up)
    balance=np.vstack([lateral@W[:3],W[3:]])
    capacity=linprog(-(up@W[:3]),A_ub=hand_bounds,b_ub=[50.,50.],A_eq=balance,b_eq=np.zeros(6),bounds=(0,None),method='highs')
    if capacity.success:supported_mass=max(0.,float(-capacity.fun/gravity_norm))
    for axis in range(-1,6):
        for sign in ([0] if axis==-1 else [-1,1]):
            target=desired.copy()
            if axis>=0:target[axis]+=sign*(1. if axis<3 else .05)
            fit=linprog(np.ones(len(columns)),A_ub=hand_bounds,b_ub=[50.,50.],A_eq=W,b_eq=target,bounds=(0,None),method='highs')
            trials.append(dict(axis=axis,sign=sign,feasible=bool(fit.success),normal_force_sum_N=float(fit.fun) if fit.success else None))
row=dict(frame=a.frame,object_mass_kg=mass,maximum_supported_mass_kg=supported_mass,near_contact_threshold_m=.001,friction_coefficient_cap=.5,normal_force_cap_per_hand_N=50.,contacts=contacts,trials=trials,all_static_trials_feasible=bool(trials) and all(t['feasible'] for t in trials),diagnostic_only=True,physical_contact_and_dynamics_not_certified=True)
(a.folder/f'grasp_wrench_{a.frame:04d}.json').write_text(json.dumps(row,indent=2));print(json.dumps({k:v for k,v in row.items() if k!='contacts'}),flush=True)
