"""Sparse sequential-QP restoration for a stalled local correction window.

Joint/rate/boundary constraints stay hard. Linearized geometry uses temporary
nonnegative restoration slack, never a clearance certificate. Re-evaluate exact
geometry after every step and retain the independent complete-trajectory audit.
"""
import numpy as np
import scipy.sparse as sp
import osqp


def project(P,Q,center,radius):
    first=max(getattr(P,'edit_first_frame',0),center-radius+1)
    last=min(getattr(P,'edit_last_frame',len(Q)-1)+1,center+radius+1);n=last-first;k=P.k;size=n*k
    seed=Q[first:last,P.indices].ravel().copy();weights=np.tile(np.where(P.active_variables,np.where(P.fingers,.3,1.),10.),n)
    D=sp.kron(sp.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n)),sp.eye(k),format='csc')
    scale=np.tile(P.velocity_limit/30,n-1);base=D@seed
    # A seed with a large joint jump cannot satisfy hard velocity constraints
    # inside a smaller fixed trust box. Enlarge only the restoration box from
    # the observed excess; native joint/rate bounds and exact geometry remain
    # authoritative. The objective still selects the smallest correction.
    excess=float(np.maximum(abs(base)-scale,0.).max(initial=0.))
    step_limit=min(.5,max(.12,1.1*excess))
    identity=sp.eye(size,format='csc');linear=[identity,D];lower=[np.maximum(P.low[first:last].ravel()-seed,-step_limit),-scale-base];upper=[np.minimum(P.high[first:last].ravel()-seed,step_limit),scale-base]
    for row,neighbor in [(0,first-1),(n-1,last)]:
        if not 0<=neighbor<len(Q):continue
        E=identity[row*k:(row+1)*k];baseline=seed[row*k:(row+1)*k];width=P.velocity_limit/30
        linear.append(E);lower.append(Q[neighbor,P.indices]-width-baseline);upper.append(Q[neighbor,P.indices]+width-baseline)
    linear=sp.vstack(linear,format='csc');lower=np.concatenate(lower);upper=np.concatenate(upper)
    locations=[(i,0.) for i in range(first,last)]
    locations.extend((i,u) for i in range(max(0,first-1),min(len(Q)-1,last)) for u in [.25,.5,.75])
    locations.extend((i,u) for i,u in getattr(P,'critical_locations',set()) if max(0,first-1)<=i<min(len(Q)-1,last))
    locations=sorted(set(locations));pairs=P.nearby_pairs(Q,locations)
    def make(v):
        T=Q.copy();T[first:last,P.indices]=(seed+v).reshape(n,k);return T
    def gaps(v):return P.gap_rows(make(v),locations,pairs,first,last)
    def tasks(v,jacobian=False):
        return P.hard_task_rows(make(v),first,last,jacobian) if hasattr(P,'hard_task_rows') else np.zeros((0,size)) if jacobian else np.zeros(0)
    def violations(v):
        g=gaps(v);lv=linear@v
        task_excess=float(np.maximum(abs(tasks(v))-.01,0.).max(initial=0.))/100
        return max(0.,float(-g.min(initial=1.))/100),max(0.,float((lower-lv).max(initial=0.)),float((lv-upper).max(initial=0.)),task_excess),float(np.maximum(-g,0.).sum()/100)
    H=sp.diags(weights,format='csc')+.2*D.T@D;gradient=.2*D.T@base
    def rank(value):return max(0.,value[1]-2e-6),value[0],value[2]
    v=np.zeros(size);initial=violations(v);best=v.copy();score=rank(initial);history=[];trust=step_limit
    for iteration in range(18):
        T=make(v);g=gaps(v);J=sp.csc_matrix(P.gap_rows(T,locations,pairs,first,last,True));m=len(g)
        A=sp.vstack([sp.hstack([linear,sp.csc_matrix((linear.shape[0],m))]),sp.hstack([J,sp.eye(m)]),sp.hstack([sp.csc_matrix((m,size)),sp.eye(m)]),sp.hstack([identity,sp.csc_matrix((size,m))])],format='csc')
        lo=np.r_[lower,J@v-g,np.zeros(m),v-trust];hi=np.r_[upper,np.full(m,np.inf),np.full(m,np.inf),v+trust]
        task=tasks(v)
        if len(task):
            taskJ=sp.csc_matrix(tasks(v,True));A=sp.vstack([A,sp.hstack([taskJ,sp.csc_matrix((len(task),m))])],format='csc')
            # Scaled tolerances: 0.1mm wrist position / 0.001rad rotation.
            # These rows have no restoration slack. The exact nonlinear filter
            # also checks them after every proposed step.
            lo=np.r_[lo,taskJ@v-task-.01];hi=np.r_[hi,taskJ@v-task+.01]
        solver=osqp.OSQP();solver.setup(P=sp.block_diag([H,sp.eye(m)*.1],format='csc'),q=np.r_[gradient,np.full(m,10.)],A=A,l=lo,u=hi,verbose=False,eps_abs=1e-7,eps_rel=1e-7,max_iter=12000,polishing=True)
        fit=solver.solve();entry=dict(iteration=iteration,status=fit.info.status,trust_rad=trust,qp_primal_residual=float(fit.info.prim_res),qp_dual_residual=float(fit.info.dual_res))
        # An iteration-limited QP may still propose an exactly useful step.
        # Its status is never a certificate: the independent filter below
        # checks hard feasibility and freshly evaluated nonlinear geometry.
        if fit.x is None or not np.isfinite(fit.x).all() or fit.info.status_val not in (1,2,7):history.append(entry);break
        proposal=fit.x[:size];chosen=None;before=violations(v)
        for alpha in [1.,.5,.25,.125]:
            trial=v+alpha*(proposal-v);after=violations(trial)
            # First restore hard feasibility, then reduce exact penetration.
            if after[1]<=max(2e-6,before[1]) and (after[0]<before[0]-1e-8 or (after[0]<=before[0]+1e-8 and (after[2]<before[2]-1e-8 or after[1]<before[1]-1e-8))):
                chosen=(trial,after,alpha);break
        entry.update(before=before,accepted=chosen is not None)
        if chosen:
            v,after,alpha=chosen;entry.update(after=after,alpha=alpha)
            if rank(after)<score:best,score=v.copy(),rank(after)
            if after[0]<=1e-8 and after[1]<=2e-6:history.append(entry);break
        else:
            trust*=.5
        history.append(entry)
        if trust<.003:break
    after=violations(best);accepted=after[1]<=max(2e-6,initial[1]) and after[0]<=initial[0]+1e-8 and (after[0]<initial[0]-1e-8 or after[2]<initial[2]-1e-8)
    if accepted:Q[first:last,P.indices]=(seed+best).reshape(n,k)
    return dict(first=first,last=last,parameterization='Sparse full-window sequential QP with exact-geometry filter',variables=size,nearby_pairs=len(pairs),accepted=bool(accepted),before=initial,after=after,restoration_slack_never_approval=True,restoration_step_bound_rad=step_limit,seed_velocity_excess_per_frame_rad=excess,iterations=history)
