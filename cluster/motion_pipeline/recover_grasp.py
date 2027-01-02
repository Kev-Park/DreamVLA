"""Reacquire the measured grasp after a change in support posture.

Use positions in the common, unmodified scene frame. A repeatable prior
grasp supplies local targets only during approach and initial loading.
After that, return to the demonstrated payload path. The object is never
placed, attached or guided during execution.
"""

import numpy as np
from .carry_refinement import fade, clamp_vec
from .coupled_patch import box_step, features, fit_cubic


def align(links, active, current, loaded, close, t, lift, end, names, legs):
    """Compare an approach with better support to a measured acquisition.

    Both are in the same registered world. Estimate a common planar
    displacement of the grasp from matched digit positions. Preserve the
    first lower-body command and never impose an object attachment. Keep
    three unshifted comparisons to isolate the arm/curl contribution.
    """
    steps = len(active)*3
    times = t[(t>=close-.10)&(t<=min(lift,close+.21))]
    assert len(times)>=4 and len(links)==steps+2
    def markers(values):
        assert np.isfinite(values).all() and values.shape[1:]==(len(times),steps+2,3)
        center=values[:,:,:steps].reshape(len(values),len(times),len(active),3,3).mean(3)
        feet=values[:,:,steps:]
        return np.median(center,axis=(0,1)),np.median(feet,axis=(0,1))
    have,feet=markers(current[0])
    goal,other_feet=markers(loaded[0])
    separation=goal-have
    shift=clamp_vec(np.median(separation[:,:2],axis=0),.099)
    assert np.linalg.norm(shift)>.005
    metrics=dict(link_names=links,window_s=times.tolist(),hand_difference_mm=(separation*1e3).tolist(),
                 foot_difference_mm=((other_feet-feet)*1e3).tolist(),planned_m=shift.tolist(),
                 estimate="median of the differences in loaded and current digit centroids")
    base,donor=current[1],loaded[1]
    change=donor["arms"].astype(float)-base["arms"]
    change[:,legs]=0.
    arms=[k for k,n in enumerate(names[:29]) if k not in legs and not n.startswith("waist_")]
    diff=donor["hands"].astype(float)-base["hands"]
    reach=fade((t-close+1.78)/1.17)
    if end<t[-1]-.55:
        reach*=fade((end+.9-t)/.7)
    load=fade((t-lift+.06)/.66)
    # Preserve the approach from the support donor. Late changes are
    # small near a tucked elbow and never modify the ankle certificate.
    levels=((0.,.3,.3),(0.,.67,.6),(0.,1.,.86),(.48,0.,0.),(.72,0.,0.),
            (.89,0.,0.),(1.,0.,0.),(.59,.39,.17),(.84,.39,.17),(1.,.39,.17),
            (.66,.74,.33),(.92,.74,.33),(1.,.09,.83),(1.,.42,.82))
    trials=[]
    for amount,early,late in levels:
        gate=(early+(late-early)*load)*reach
        body=np.zeros_like(change)
        body[:,arms]=gate[:,None]*change[:,arms]
        trial=dict(translation_m=(amount*shift).tolist(),pre=early,post=late)
        trials.append((body,gate[:,None]*diff,trial))
    return metrics,trials


def interpolate(base, donor, clocks, t, lift, legs):
    """Test blends of two confirmed grasps, separately before and after lift.

    Early and late mixes can differ because an arm avoiding an obstacle
    can change the balance at the end of a carry. Use a convex combination
    for the time map itself. This keeps it monotone and bounds the preview.
    """
    a=donor["arms"].astype(float)-base["arms"]
    h=donor["hands"].astype(float)-base["hands"]
    assert not a[:,legs].any()
    pre,post=map(np.asarray,clocks)
    assert pre.shape==post.shape==t.shape
    gate=fade((t-lift+.35)/.68)
    candidates=[]
    for early,late in ((.0625,.0625),(.125,.125),(.25,.25),(.375,.375),
                       (.5,.5),(.625,.625),(.75,.75),(.875,.875),(.95,.95),
                       (0.,.5),(.5,0.),(0.,1.),(1.,0.),(.75,.25)):
        f=early+(late-early)*gate
        clock=(1.-late)*pre+late*post
        assert np.diff(clock).min()>=-1.e-6 and np.diff(clock).max()<=.1
        candidates.append((a*f[:,None],h*f[:,None],dict(pre=early,post=late),clock.tolist()))
    return candidates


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
