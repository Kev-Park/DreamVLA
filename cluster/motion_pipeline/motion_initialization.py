"""Contact-aware numerical guesses; never accepted or used as fixed motion targets."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from .runtime import upstream


def carry_guess(robot,obj,contacts,state,targets,forces,duration,object_guess=None):
    upstream()
    import casadi as ca
    from anyto.ik import solve_pose_ik
    from anyto.math import fd_vel_acc
    count=targets['object'].shape[1];alpha=np.linspace(0,1,count)
    oq=np.repeat(state['object'],count,axis=1)
    delta=targets['object'][:3,-1]-state['object'][:3,0]
    # A rising carry starts lifting before most forward translation, as seen
    # in the source. This affects initialization only; the optimizer is free
    # to alter every intermediate pose and still tracks the original evidence.
    horizontal=alpha**2 if delta[2]>0 else alpha
    vertical=2*alpha-alpha**2 if delta[2]>0 else alpha
    oq[:2]+=delta[:2,None]*horizontal
    oq[2]+=delta[2]*vertical
    oq[3:7]=Slerp([0,1],Rotation.from_quat(np.array([state['object'][3:7,0],targets['object'][3:7,-1]])))(alpha).as_quat().T
    if object_guess is not None:
        if object_guess.shape!=oq.shape or not np.allclose(object_guess[:,0],state['object'][:,0],atol=1e-8):
            raise ValueError('Object initial guess must preserve the declared seed and knot count')
        oq=object_guess.copy()
    qsym=ca.SX.sym('q',robot.nq);_,_,positions=robot.tree.sx_frames_fk(qsym)
    foot_ids=[fid for c in contacts if c.kind=='surface' for fid in c.frame_ids]
    grasp=next(c for c in contacts if c.kind=='coupled');all_ids=foot_ids+list(grasp.frame_ids)
    points=ca.Function('initial_contact_points',[qsym],[ca.vertcat(*[positions[fid] for fid in all_ids])])
    initial=np.asarray(points(state['robot'][:,0])).ravel();foot_target=initial[:3*len(foot_ids)]
    qr=np.repeat(state['robot'],count,axis=1);errors=[]
    for k in range(1,count):
        op=obj.tree.frame_placements(oq[:,k])[3]
        target=np.r_[foot_target,np.concatenate([op[fid] for fid in grasp.frame_ids_b])]
        previous=qr[:,k-1].copy();reference=targets['robot'][:,k]
        def residual(q,z):
            return np.r_[(np.asarray(points(q)).ravel()-target)/.001,
                         .2*(q[robot.iq]-previous[robot.iq]),
                         .05*(q[robot.iq]-reference[robot.iq])]
        qr[:,k]=solve_pose_ik(robot,previous,residual,p_ref=state['robot'][:3,0],
            R_ref=Rotation.from_quat(state['robot'][3:7,0]),
            dp_lb=(-.2,-.2,-.3),dp_ub=(.2,.2,.3),q_margin=0.,max_nfev=120,align_quat=previous[3:7])
        error=np.asarray(points(qr[:,k])).ravel()-target
        errors.append(dict(knot=k,maximum_contact_coordinate_error_m=float(abs(error).max())))
    times=np.linspace(0,duration,count);bodies={}
    for name,r,q in (('robot',robot,qr),('object',obj,oq)):
        v,a=fd_vel_acc(r.tree,q,times);bodies[name]=dict(Q=q,V=v,A=a)
    guess=[dict(T=duration,bodies=bodies,contacts={name:dict(F=np.repeat(f,count,axis=1)) for name,f in forces.items()})]
    receipt=dict(method='AnyTO pose IK along source-conditioned object path' if object_guess is not None else
                 'AnyTO pose IK along rising-then-forward numerical carry guess',
        changes_final_targets=False,changes_physical_limits=False,accepted=False,
        maximum_contact_coordinate_error_m=max(x['maximum_contact_coordinate_error_m'] for x in errors),knots=errors,
        limitations=['Initial guess only; collision and dynamic feasibility are not established.'])
    return guess,receipt
