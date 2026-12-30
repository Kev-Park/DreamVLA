"""Conditional constant XY placement after an attributed arm-only failure.

Scene and object trajectories remain fixed. The same displacement applies to
the complete robot trajectory, including both planted feet. This is a candidate
construction step; final floor/support/collision and video checks remain required.
"""
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation
from .reference_diagnostics import digest


def refine(problem,Q,history):
    P=problem;P.add_collisions(Q);bad,depth=P.bad_intervals(Q)
    first,last=P.model.clip['contact_interval'];samples=np.unique(np.r_[np.linspace(0,len(Q)-1,10,dtype=int),sorted(bad,key=bad.get,reverse=True)[:4]])
    worst_wrist=0.
    for i in samples:
        P.model.pose(Q[i],P.objects[i],P.names,collisions=False)
        for side in P.model.clip['active_hands']:
            b=P.m.body(side+'_wrist_yaw_link').id
            worst_wrist=max(worst_wrist,float(np.linalg.norm(P.d.xpos[b]-P.targets[side][i][0])))
    if not hasattr(P,'last_initialization_file'):
        file=P.output_dir/'arm_only_placement_input.npz'
        np.savez(file,time=P.clock,qpos=Q,object_pose_wxyz=P.objects,joint_names=np.array(P.names))
        P.last_initialization_file=file
    evidence=dict(arm_only_maximum_depth_m=depth,arm_only_maximum_sampled_wrist_error_m=worst_wrist,arm_only_initialization=str(P.last_initialization_file),arm_only_initialization_sha256=digest(P.last_initialization_file))
    # Some object/body collisions have exactly zero derivative with respect to
    # every allowed arm/finger joint. Repeated arm windows cannot repair them.
    blockers=set()
    for i in range(len(Q)):
        for scenario in range(2 if P.tracking_clearance else 1):
            P.model.pose(Q[i],P.objects[i],P.names)
            if scenario:previous=P.tracking_clearance.apply(i);mj.mj_collision(P.m,P.d)
            for hit in P.model.collisions():
                a,b=[P.m.geom(n).id for n in hit['geoms']]
                if getattr(P,'preserved_load_contact',lambda a,b:False)(a,b):continue
                preserved_hand_pair=getattr(P,'preserve_cartesian_hand_geometry',False) and P.fixed_hand_body_pair(a,b)
                if hit['category']!='object_robot' and not preserved_hand_pair:continue
                if scenario and not P.tracking_clearance.eligible(a,b,i):continue
                if not P.pair_controllable(a,b,i):blockers.add((i,0.,a,b,scenario))
            if scenario:P.tracking_clearance.restore(previous)
    # Include independently discovered interpolation witnesses. Checking only
    # video timestamps can leave a body obstruction between two safe poses.
    for hit in getattr(P,'immutable_contacts',[]):
        a,b=[P.m.geom(n).id for n in hit['geoms']]
        if getattr(P,'preserved_load_contact',lambda a,b:False)(a,b):continue
        preserved_hand_pair=getattr(P,'preserve_cartesian_hand_geometry',False) and P.fixed_hand_body_pair(a,b)
        if 'demo_object' not in hit['bodies'] and not preserved_hand_pair:continue
        if not P.pair_controllable(a,b,hit['frame'],hit['fraction']):
            blockers.add((hit['frame'],hit['fraction'],a,b,hit.get('error_scenario_index',0)))
    blockers=sorted(blockers)
    if blockers:
        def fixed_residual(v):
            values=[]
            shifted=Q.copy();shifted[:,:2]+=v
            for i,u,a,b,scenario in blockers:
                # The ordinary arm-window interpolator intentionally takes
                # fixed root/legs from P.seed. A placement proposal must query
                # its proposed root, including between-frame witnesses.
                following=min(i+1,len(Q)-1)
                row=(1-u)*shifted[i]+u*shifted[following]
                stamp=(i+u)/30;row[3:7]=P.rootrot(stamp).as_quat()[[3,0,1,2]]
                obj=(1-u)*P.objects[i]+u*P.objects[following]
                obj[3:]=P.objrot(stamp).as_quat()[[3,0,1,2]]
                P.model.pose(row,obj,P.names,collisions=False)
                if scenario:previous=P.tracking_clearance.apply(i,u)
                if getattr(P,'preserve_cartesian_hand_geometry',False):
                    # Cartesian restoration keeps each hand in world space;
                    # predict that geometry while translating the lower body.
                    # Only query geometry is changed, never native physics.
                    delta=P.model.R.T@np.r_[v,0.]
                    for side in P.model.clip['active_hands']:
                        geoms=np.unique(np.concatenate(list(P.model.hands[side].values())))
                        P.d.geom_xpos[geoms]-=delta
                values.append(200*min(0.,mj.mj_geomDistance(P.m,P.d,a,b,.03,None)-.0005))
                if scenario:P.tracking_clearance.restore(previous)
            return np.r_[values,.1*v]
        fit=least_squares(fixed_residual,np.zeros(2),bounds=(-.12,.12),max_nfev=60,ftol=1e-10,xtol=1e-10,gtol=1e-10)
        after=float(min(fixed_residual(fit.x)[:-2],default=0.)/200+.0005)
        accepted=bool(after>=-1e-6 and np.linalg.norm(fit.x)>.0001)
        meta=dict(attempted=True,accepted=accepted,arm_only_evidence=evidence,
                  fixed_body_blockers=[dict(frame=i,fraction=u,geoms=[P.m.geom(a).name,P.m.geom(b).name],error_scenario_index=scenario,active_joint_gap_gradient_norm=0.) for i,u,a,b,scenario in blockers],
                  method='Minimum constant XY placement for object/body contacts uncontrollable by the active arm/finger joints.',
                  translation_world_m=np.r_[fit.x,0.].tolist() if accepted else [0.,0.,0.],
                  proposed_translation_world_m=np.r_[fit.x,0.].tolist(),minimum_blocker_gap_lower_bound_m=after,
                  bound_per_axis_m=.12,scene_and_object_fixed=True,evaluations=fit.nfev)
        history.append(dict(coherent_root_placement=meta));print('FIXED_BODY_PLACEMENT',meta,flush=True)
        if accepted:
            offset=np.r_[fit.x,0.];Q=Q.copy();Q[:,:3]+=offset;P.seed=P.seed.copy();P.seed[:,:3]+=offset
            arrival=max(1,first-12);u=np.clip(P.clock/max(P.clock[arrival],1e-6),0.,1.);blend=u*u*u*(10+u*(-15+6*u));delta=P.model.R.T@offset
            for side in P.model.clip['active_hands']:
                P.targets[side]=[(p+(1-blend[i])*delta,B) for i,(p,B) in enumerate(P.targets[side])]
            P.plan_guess=Q[:,P.indices].copy();Q=P.initialize_trajectory(Q,history)
            return Q,meta
    if depth<.005 and worst_wrist<.015:
        return Q,dict(attempted=False,arm_only_evidence=evidence,translation_world_m=[0.,0.,0.])
    arm=np.flatnonzero(~P.fingers);cols=P.indices[arm];k=len(cols);pairs=sorted(P.pairs);active=P.model.clip['active_hands']
    seed=np.r_[0.,0.,Q[samples[:,None],cols].ravel()]
    low=np.r_[-.12,-.12,P.low[samples[:,None],arm].ravel()];high=np.r_[.12,.12,P.high[samples[:,None],arm].ravel()]
    count=6*len(active)+k+len(pairs);sparsity=lil_matrix((len(samples)*count+2,len(seed)),dtype=int)
    for j in range(len(samples)):
        sparsity[j*count:(j+1)*count,:2]=1;sparsity[j*count:(j+1)*count,2+j*k:2+(j+1)*k]=1
    sparsity[-2:,:2]=1
    def residual(v):
        rows=[]
        for j,i in enumerate(samples):
            q=Q[i].copy();q[:2]+=v[:2];q[cols]=v[2+j*k:2+(j+1)*k];P.model.pose(q,P.objects[i],P.names,collisions=False)
            for side in active:
                b=P.m.body(side+'_wrist_yaw_link').id;p,B=P.targets[side][i]
                rows.extend([20*(P.d.xpos[b]-p),.8*Rotation.from_matrix(B@P.d.xmat[b].reshape(3,3).T).as_rotvec()])
            rows.append(P.reg[arm]*(q[cols]-Q[i,cols]))
            rows.append(np.array([200*min(0.,mj.mj_geomDistance(P.m,P.d,a,b,.03,None)-.00025) for a,b in pairs]))
        rows.append(.2*v[:2]);return np.concatenate(rows)
    before=float(np.linalg.norm(residual(seed)));fit=least_squares(residual,np.clip(seed,low+1e-9,high-1e-9),jac_sparsity=sparsity.tocsr(),bounds=(low,high),max_nfev=70,ftol=1e-8,xtol=1e-8,gtol=1e-8)
    after=float(np.linalg.norm(residual(fit.x)));offset=np.r_[fit.x[:2],0.]
    accepted=bool(after<before*.9 and np.linalg.norm(offset)>.001)
    meta=dict(attempted=True,accepted=accepted,arm_only_evidence=evidence,sample_frames=samples.tolist(),before_residual_norm=before,after_residual_norm=after,
              evaluations=fit.nfev,translation_world_m=offset.tolist() if accepted else [0.,0.,0.],bound_per_axis_m=.12,scene_and_object_fixed=True)
    history.append(dict(coherent_root_placement=meta));print('COHERENT_PLACEMENT',meta,flush=True)
    if not accepted:return Q,meta
    Q=Q.copy();Q[:,:3]+=offset;P.seed=P.seed.copy();P.seed[:,:3]+=offset
    for j,col in enumerate(cols):Q[:,col]=np.interp(P.clock,P.clock[samples],fit.x[2:].reshape(len(samples),k)[:,j])
    # Initial neutral posture follows the new body placement. Acquisition and
    # transport targets remain tied to the independent world object trajectory.
    arrival=max(1,first-12);u=np.clip(P.clock/max(P.clock[arrival],1e-6),0.,1.);blend=u*u*u*(10+u*(-15+6*u))
    delta=P.model.R.T@offset
    for side in active:P.targets[side]=[(p+(1-blend[i])*delta,B) for i,(p,B) in enumerate(P.targets[side])]
    P.plan_guess=Q[:,P.indices].copy()
    Q=P.initialize_trajectory(Q,history)
    return Q,meta
