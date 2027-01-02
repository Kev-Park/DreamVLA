"""Fit the inverse of observed tracking responses around a new stance.

An arm correction computed at a frozen robot pose also changes the next
free execution's shoulder, hips and balance. Use measured changes of the
palm and fingers across an earlier family of commands to estimate this
coupling. Hold the leg plan and motor commands fixed. Use the local
Jacobian for the part no measured perturbation could explain.
"""
import numpy as np
from scipy.optimize import lsq_linear

from .carry_refinement import fade, clamp_vec
from .coupled_patch import box_step, features, fit_cubic


def corrections(m,c,t,q,obj,names,record,base,donor,close,lift,end,lo,hi,pool,report,observe):
    sides=c["active_hands"]
    cols=np.array([i for i,n in enumerate(names[:29]) if
                   n.startswith("waist_") or (any(n.startswith(s+"_") for s in sides)
                   and any(k in n for k in ("shoulder","elbow","wrist")))])
    dofs=m.m.jnt_dofadr[[m.m.joint(names[i]).id for i in cols]]
    assert len(cols)==3+7*len(sides)
    selected=[(r,e) for r,e in donor["cases"] if e["longest_event_s"]>.075]
    assert selected
    # Fit only to the acquired part of a prior load. Do not use its
    # obstructed return, or exclude any case from subsequent scoring.
    db,J,_,ok=features(m,c,t,names,q,obj,record,base,cols,dofs)
    dg,_,_,valid=features(m,c,t,names,q,obj,record,dict(donor,cases=selected),cols,dofs)
    links=["pelvis","left_ankle_roll_link","right_ankle_roll_link"]
    links += [s+"_"+k+"_link" for s in sides for k in
              ("wrist_yaw","hand_thumb_2","hand_index_1","hand_middle_1")]
    # Dense observations at contact and around the first loaded crossover.
    idx=np.flatnonzero((t>=close-.55)&(t<=min(end,lift+1.5)))[::2]
    S=t[idx]
    assert min(ok[idx])>.95 and min(valid[idx])>.95
    root=observe(base,report,links,S)
    data=[]
    for v in pool:
        if v["root"]!=base["root"] or v is base or v["variant"]=="control":
            continue
        d=v["arms"].astype(float)-base["arms"]
        if abs(d).max()<1.e-4 or not np.array_equal(v["hands"],base["hands"]):
            continue
        assert not np.delete(d,cols,axis=1).any()
        p=observe(v,report,links,S)
        if p is None or len(p)<2 or np.max(abs(p.mean(0)-root.mean(0)))>.46:
            continue
        data.append((v["variant"],d[:,cols],p.mean(0)-root.mean(0),p.std(0)))
    assert len(data)>=4, "need repeated perturbations on the same stance"
    edits,Y,noise=[np.stack([v[i] for v in data]) for i in range(1,4)]
    held=fade((t-lift-.02)/.54)
    active=fade((t-close+.55)/.47)*fade((lift+1.5-t)/1.22)
    ids=[0,4,5,6]
    # Linearized marker errors are in the immutable scene frame.
    loaded=clamp_vec(db,.19)
    early=clamp_vec(db-dg,.25)
    goal=early+(loaded-early)*held[:,None,None,None]
    g=np.zeros_like(root[0])
    g[:,3:]=goal[idx][:,:,ids].reshape(len(idx),-1,3)
    radius=np.sqrt(np.mean(edits**2,axis=(1,2)))
    keep=(S>=close-.15)&(S<=lift+.06)
    ax=np.array([m.m.body(k).id for k in links[:3]])
    target=[]
    for j in idx:
        m.pose(q[j],obj[j],names,collisions=False)
        target.append(m.d.xpos[ax]@m.R.T+m.t)
    shift=np.asarray(target)-root.mean(0)[:,:3]
    info=dict(variants=[row[0] for row in data],
              donor_cases=[r["data_sha256"] for r,e in selected],
              wrist_gap_mm=np.round(np.median(g[keep,3::4],0)*1000,2).tolist(),
              observed_step_mm=np.round(np.median(Y[:,keep,2,0],1)*1000,2).tolist())
    prior=base["arms"][:,cols]
    lower=np.minimum(0.,np.maximum(-.39,lo[:,cols]-prior))
    upper=np.maximum(0.,np.minimum(.39,hi[:,cols]-prior))
    waist=np.array([names[i].startswith("waist_") for i in cols])
    ygate=fade((t-close+1.15)/.64)*fade((lift+1.81-t)/1.37)
    # Both the noise penalty and the trust region are in units of motion
    # displacement. Fractions are dimensionless. No in-simulator updates.
    def solve(target_fraction,stance,unmodeled,ridge,blend):
        desired=g.copy()
        desired[:,:3]=shift*stance
        desired[:,3:]*=target_fraction
        w=np.ones_like(desired)
        w[:,:3]*=.46+stance
        w[:,3::4]*=1.22
        w*=np.sqrt(.09+active[idx,None,None]) / np.sqrt(len(idx))
        def stack(x):
            base=x*w
            if len(sides)==2:
                span=base[...,3:7,:]-base[...,7:11,:]
                base=np.concatenate([base,span],axis=-2)
            return base.reshape(*x.shape[:-3],-1)
        P=stack(Y)
        penalty=np.linalg.norm(stack(noise),axis=1)
        reg=np.sqrt(penalty**2+(ridge*(1.+radius/.082))**2)
        fit=lsq_linear(np.vstack([P.T,np.diag(reg)]),np.r_[stack(desired),np.zeros(len(P))],
                       bounds=(-.95,1.45),method="bvls")
        assert fit.success
        coef=fit.x/max(1.,np.abs(fit.x).sum()/4.)
        arm=np.tensordot(coef,edits,axes=1)
        expect=np.tensordot(coef,Y,axes=1)
        residual=desired[:,3:]-expect[:,3:]
        # Convert the remaining world-space error to a bounded joint
        # displacement without solving for a floating base.
        A=J[idx][:,:,ids].reshape(len(S),-1,len(cols))
        B=residual.reshape(len(S),-1)
        physical=np.clip(arm,lower,upper)
        fine=box_step(A,B,lower[idx]-physical[idx],upper[idx]-physical[idx],
                      np.where(waist,.215,.121))
        u=np.column_stack([np.interp(t,S,f) for f in fine.T])
        fine=fit_cubic(t,u*ygate[:,None])
        # Preserve the best recorded command after the local interval.
        envelope=1.-blend*fade((t-lift-.16)/.92)
        change=np.zeros_like(base["arms"],dtype=float)
        refined=(arm+unmodeled*fine)*envelope[:,None]
        change[:,cols]=np.clip(refined,lower,upper)
        meta=dict(fraction=target_fraction,stance=stance,refit=unmodeled,ridge=ridge,fade=blend,
                  weights=coef.tolist(), predicted_grasp_mm=float(np.sqrt(np.mean(np.sum(
                  (g[keep,3:]-expect[keep,3:])**2,axis=-1)))*1000))
        return meta,change
    grid=[(x,z,r,.016,0.) for x in (.75,1.12,1.55) for z in (0.,.58) for r in (0.,.86)]
    grid.extend([(1.,.15,1.25,.006,1.),(1.35,0.,.42,.006,.78)])
    return info,[solve(*opts) for opts in grid]
