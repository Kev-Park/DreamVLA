"""Reacquire the measured grasp after a change in support posture.

Use positions in the common, unmodified scene frame. A repeatable prior
grasp supplies local targets only during approach and initial loading.
After that, return to the demonstrated payload path. The object is never
placed, attached or guided during execution.
"""

import numpy as np
from .carry_refinement import fade, clamp_vec
from .coupled_patch import box_step, features, fit_cubic


def proposals(m,c,t,q,obj,names,record,base,donor,close,lift,end,lo,hi):
    sides=c["active_hands"]
    def use(name):
        return name.startswith("waist_") or (
            any(name.startswith(h+"_") for h in sides)
            and any(j in name for j in ("shoulder","elbow","wrist")))
    cols=np.array([j for j,n in enumerate(names[:29]) if use(n)])
    joints=[m.m.joint(names[i]).id for i in cols]
    dofs=m.m.jnt_dofadr[joints]
    n,d=len(t),len(cols)
    assert len(cols)==3+7*len(sides)
    waist=np.array([names[i].startswith("waist_") for i in cols])
    assert len(base["cases"])>=2 and len(donor["cases"])>=2
    load=[e["longest_event_s"] for r,e in donor["cases"]]
    assert max(load)>.075, (c["clip"],"no observed acquisition",load)
    # The subtraction cancels any bias shared by both reference registrations.
    # Do not let a failed carry from either trajectory become a new goal.
    db,J,_,valid=features(m,c,t,names,q,obj,record,base,cols,dofs)
    dg,_,_,common=features(m,c,t,names,q,obj,record,donor,cols,dofs)
    diff=db-dg
    valid=np.minimum(valid,common)
    a=base["arms"][:,cols]
    lower=np.maximum(lo[:,cols]-a,-.36)
    upper=np.minimum(hi[:,cols]-a,.36)
    assert np.max(lower)<.0011 and np.min(upper)>-.0011
    start=fade((t-close+1.38)/.76)
    finish=fade((end+.63-t)/.60) if end<t[-1]-.35 else np.ones_like(t)
    held=fade((t-lift-.03)/.54)
    target=clamp_vec(db,.24)
    # Constrain mutual span independently of position in a two-hand grasp.
    def stack(M,x,weights):
        A=(M*weights[...,None,None]).reshape(n,-1,d)
        b=(x*weights[...,None]).reshape(n,-1)
        if len(sides)==2:
            span=lambda z:z[:,0,:7]-z[:,1,:7]
            A=np.concatenate([A,.82*span(M).reshape(n,-1,d)],axis=1)
            b=np.concatenate([b,.82*span(x).reshape(n,-1)],axis=1)
        return A,b
    ix=(t>=close-.12)&(t<=lift+.13)
    assert np.all(valid[ix]>.95)
    info=dict(loaded_duration_s=load,
        wrist_shift_mm=np.round(np.median(diff[ix,:,0],axis=0)*1000,2).tolist(),
        digit_shift_mm=np.round(np.median(diff[ix,:,4:7],axis=0)*1000,2).tolist(),
        first_adjusted_s=float(t[np.flatnonzero(start>0)[0]]))
    # Sample regularization, waist participation, timing and target mix.
    # Apply each correction to the same leg solution and unchanged drive.
    options=((.65,0.,0.,.65,0.),(1.,0.,0.,.65,0.),(1.34,0.,0.,1.,0.),
             (.65,.55,0.,.65,0.),(1.,.55,0.,.65,0.),(1.34,.55,0.,1.,0.),
             (.82,1.,0.,1.,0.),(1.20,1.,0.,1.,0.),(1.50,1.,0.,1.,0.),
             (1.,.6,.10,1.,0.),(1.,.6,-.08,1.,0.),(.96,1.,0.,1.,.5),
             (1.23,.6,.06,.45,.35),(.92,.35,0.,.12,0.))
    trials=[]
    for gain,torso,lead,follow,mix in options:
        # Blending toward the demonstration is useful when the witnessed
        # prior grip was only fleeting. Keep its actual digit timing.
        weight=held[:,None,None,None]
        acquire=(1.-mix)*clamp_vec(diff,.24)+mix*target
        goal=acquire*(1.-weight)+follow*target*weight
        goal[:,:,7]*=.28
        scale=np.broadcast_to(np.array([1.,.68,.68,.68,1.18,1.18,1.18,.35]),db.shape[:-1])
        A,b=stack(J,goal,scale)
        limits=np.where(waist,torso,1.)
        regularizer=.088*np.where(waist,1.85,1.)
        low=np.minimum(0.,lower*limits)
        high=np.maximum(0.,upper*limits)
        step=box_step(A,b*gain,low,high,regularizer)
        step=fit_cubic(t,step*valid[:,None])
        if lead:
            step=np.stack([np.interp(t+lead,t,z) for z in step.T],axis=1)
        step=np.clip(step,low,high)*(start*finish)[:,None]
        arm=np.zeros_like(base["arms"],dtype=float)
        arm[:,cols]=step
        assert not arm[:4].any() and np.isfinite(arm).all()
        residual=goal-np.einsum("nhpij,nj->nhpi",J,step)
        params=dict(gain=gain,waist_fraction=torso,lead_s=lead,follow=follow,
                    witness_mix=mix,predicted_grasp_mm=float(
                      np.sqrt(np.mean(np.sum(residual[ix,:,:7]**2,axis=-1)))*1000))
        trials.append((params,arm))
    return info,trials
