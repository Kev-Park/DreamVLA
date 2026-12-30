"""Collision-aware pregrasp aperture and minimal workspace approach projection."""
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.ndimage import maximum_filter1d,gaussian_filter1d


def open_preshape(model,held,object_pose,names,side):
    q=held.copy();model.pose(q,object_pose,names,collisions=False);wrist=model.m.body(side+'_wrist_yaw_link').id
    p=model.R@model.d.xpos[wrist]+model.t;center=model.R@model.d.xipos[model.obj]+model.t;out=p-center;out/=np.linalg.norm(out)
    selected=[j for j,n in enumerate(names[29:]) if n.startswith(side+'_')];cols=36+np.array(selected);joints=np.array([model.m.joint(names[29+j]).id for j in selected]);dofs=model.m.jnt_dofadr[joints]
    prior=q[cols].copy();lo,hi=model.m.jnt_range[joints].T;pairs=set();hand=np.concatenate(list(model.hands[side].values()))
    if model.clip.get('native_hand_target_limits'):
        from .native_hand_bounds import planning_bounds
        lo,hi=planning_bounds(model,[names[29+j] for j in selected]).T
    distances=np.linspace(0,.16,9)
    for outer in range(3):
        model.pose(q,object_pose,names)
        for hit in model.collisions():
            if hit['category']=='robot_robot' and any(side+'_hand_' in body for body in hit['bodies']):pairs.add((0,*[model.m.geom(name).id for name in hit['geoms']]))
        for step,delta in enumerate(distances):
            ghost=object_pose.copy();ghost[:3]-=delta*out;model.pose(q,ghost,names,collisions=False)
            for ga in hand:
                lower=np.linalg.norm(model.d.geom_xpos[model.object_geoms]-model.d.geom_xpos[ga],axis=1)-model.m.geom_rbound[model.object_geoms]-model.m.geom_rbound[ga]
                for gb in model.object_geoms[lower<.012]:
                    if mj.mj_geomDistance(model.m,model.d,int(ga),int(gb),.012,None)<.012:pairs.add((step,int(ga),int(gb)))
        features=sorted(pairs)
        def value(v,jacobian=False):
            probe=q.copy();probe[cols]=v;rows=[];jac=[];last=None
            for step,ga,gb in features:
                if step!=last:
                    ghost=object_pose.copy();ghost[:3]-=distances[step]*out;model.pose(probe,ghost,names,collisions=False);last=step
                margin=.003 if 'object' in [model.kinds[ga],model.kinds[gb]] else .00015
                points=np.zeros(6);gap=mj.mj_geomDistance(model.m,model.d,ga,gb,.04,points);rows.append(100*min(0.,gap-margin));gradient=np.zeros(len(cols))
                if gap<margin and abs(gap)>1e-9:
                    n=(points[3:]-points[:3])/gap
                    if n@(model.d.geom_xpos[gb]-model.d.geom_xpos[ga])<0:n=-n
                    P,A=np.zeros((2,3,model.m.nv));U,V=np.zeros((2,3,model.m.nv));mj.mj_jac(model.m,model.d,P,A,points[:3],int(model.m.geom_bodyid[ga]));mj.mj_jac(model.m,model.d,U,V,points[3:],int(model.m.geom_bodyid[gb]));gradient=100*n@(U[:,dofs]-P[:,dofs])
                jac.append(gradient)
            return np.r_[rows,.015*(v-prior)] if not jacobian else np.vstack([jac,np.eye(len(v))*.015])
        fit=least_squares(value,np.clip(q[cols],lo+1e-9,hi-1e-9),jac=lambda v:value(v,True),bounds=(lo,hi),max_nfev=70,ftol=1e-9,xtol=1e-9,gtol=1e-9);q[cols]=fit.x
    gap=[]
    for delta in np.linspace(0,.16,33):
        ghost=object_pose.copy();ghost[:3]-=delta*out;model.pose(q,ghost,names,collisions=False);gap.append(model.gaps(hand)['gap_m'])
    return q[36:].copy(),dict(minimum_swept_gap_m=float(min(gap)),joint_change_rad=float(abs(q[cols]-prior).max()),query_samples=33,feasible=bool(min(gap)>.001))


def project_workspace(model,held,held_object,names,side,position,rotation,finger,objects,arrival):
    model.pose(held,held_object,names,collisions=False);wrist=model.m.body(side+'_wrist_yaw_link').id;origin=model.R@model.d.xpos[wrist]+model.t;basis=model.R@model.d.xmat[wrist].reshape(3,3)
    hand=np.concatenate(list(model.hands[side].values()));shift=np.zeros(len(position));directions=np.zeros_like(position)
    def gap(i,delta):
        p=position[i]+delta*directions[i];relative=rotation[i].T;ghost=np.r_[origin+basis@relative@(objects[i,:3]-p),(Rotation.from_matrix(basis@relative)*Rotation.from_quat(objects[i,[4,5,6,3]])).as_quat()[[3,0,1,2]]]
        q=held.copy();q[36:]=finger[i];model.pose(q,ghost,names,collisions=False);return model.gaps(hand)['gap_m']
    for i in range(arrival):
        center=objects[i,:3]+Rotation.from_quat(objects[i,[4,5,6,3]]).apply(model.m.body_ipos[model.obj]);directions[i]=position[arrival]-center;directions[i]/=np.linalg.norm(directions[i])
        if gap(i,0)>=.0015:continue
        safe=.20
        if gap(i,safe)<.0015:raise ValueError('No bounded collision-free pregrasp approach')
        for delta in np.linspace(.20,0,25)[1:]:
            if gap(i,delta)<.0015:
                lo,hi=delta,safe
                for _ in range(9):
                    mid=(lo+hi)/2
                    if gap(i,mid)>=.0015:hi=mid
                    else:lo=mid
                shift[i]=hi;break
            safe=delta
    shift[:arrival]=gaussian_filter1d(maximum_filter1d(shift[:arrival],7),1.2)
    for i in range(arrival):
        for _ in range(10):
            if gap(i,shift[i])>=.001:break
            shift[i]+=.001
    return position+shift[:,None]*directions,dict(maximum_workspace_correction_m=float(shift.max()),corrected_frames=int((shift>1e-6).sum()),method='Conservative radial signed-distance projection of the dense retargeting prior; swept-aperture preshape. No object trajectory changes.')
