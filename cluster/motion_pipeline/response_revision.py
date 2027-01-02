"""Correct the first divergence of a stored free-body pickup.

If repeated executions acquired the object, fit the rigid transport at its
measured center. Protect the command lookahead preceding acquisition. Otherwise
use trial-to-trial motion of the finger links to fit a *simultaneous* contact
from observed commands. Screen these hypotheses again in free-body physics.
No new policy inputs, reference edits, force overrides or actor updates.
"""
from pathlib import Path
import argparse
import json

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .carry_refinement import clamp_vec, fade, rank, smooth
from .contact_score import load_episode
from .coupled_patch import box_step, fit_cubic, run_proposals
from .grip_clock import measured_grip
from .reference_diagnostics import RegisteredModel


def at_clock(x, t, dt):
    return np.stack([np.interp(t+dt,t,a) for a in x.T],axis=1)


def approach_samples(m, c, t, rec, obj, names, blocks, start):
    """Actual closure response to complete joint sequences, including waist coupling."""
    side=c["active_hands"]
    links=[s+"_hand_"+k+"_link" for s in side for k in ("thumb_2","index_1","middle_1")]
    ids=[rec["body_names"].tolist().index(k) for k in links]
    # Use the three pads from before closure through first contact, including
    # approach velocity. Never condition a command on future trial outcomes.
    frames=np.maximum(0,np.arange(start-8,start+3,2))
    goal=rec["object_local_xyz"][frames][:,ids]
    R=Rotation.from_quat(obj[frames][:,[4,5,6,3]]).as_matrix()
    expected=goal@np.transpose(R,(0,2,1))+obj[frames,None,:3]
    observed=[]
    keep=[]
    for b in blocks:
        poses=[]
        if b["variant"]=="control" or b["arms"][:31].any():
            continue
        assert b["names"]==names
        if not all(r["duration_s"]>t[frames[-1]] for r,_ in b["cases"]):
            continue
        if any(e["maximum_early_shift_mm"]>30 for _,e in b["cases"]):
            continue
        report=b["path"]/"report.json"
        inds=json.loads(report.read_text())["native_link_names"]
        select=[inds.index(k) for k in links]
        for r,_ in b["cases"]:
            z=load_episode(b["path"],r)
            raw=z["native_link_position"][:,select,:]
            clock=z["time"][z["native_link_index"]]
            v=np.stack([np.interp(t[frames],clock,ch) for ch in raw.reshape(len(raw),-1).T],1)
            poses.append(v.reshape(expected.shape))
        observed.append(np.mean(poses,axis=0))
        keep.append(b)
    assert len(keep)>=3
    observed=np.stack(observed)
    delta=expected[None]-observed
    assert np.isfinite(delta).all()
    # Angular error matters for opposition. Giving the whole hand centroid
    # extra weight prevents three disagreement vectors cancelling each other.
    weight=np.array([.27,.45,.8,1.,1.,.83])[:,None,None]
    err=delta*weight[None]
    size=np.linalg.norm(err.reshape(len(keep),-1),axis=1)
    priors=size+.0007*np.array([max(0,rank(s)) for s in keep])
    index=int(priors.argmin())
    b=keep[index]
    A=np.stack([v["arms"] for v in keep])
    X=A-A[index]
    # Nearby executions estimate the actual response of the tracker, including
    # the displacement of the other hand. Use a bounded affine combination, not
    # an unrestricted inversion of this generally ill-conditioned response.
    def empirical(vertical, strength, scale):
        w=np.array([1.,1.,vertical])
        D=((err[index]-err)*w).reshape(len(keep),-1).T
        rhs=(err[index]*w).ravel()
        dist=np.sqrt(np.mean((X[:,frames]**2),axis=(1,2)))
        reg=.057+2.0*dist
        # Penalize a distant command and resolve in the small trial basis.
        coeff=np.linalg.solve(D.T@D+np.diag((reg*strength)**2),D.T@rhs)
        coeff/=max(1.,np.linalg.norm(coeff,1)/3.3)
        step=np.tensordot(coeff,X,axes=(0,0))
        return b["arms"]+scale*step
    return b,empirical,dict(n_observed=len(keep),number_of_frames=len(frames),
             measured_error_at_contact_mm=(1000*delta[index,-2]).round(2).tolist(),
             base=str(b["root"])+"/"+b["variant"])


def transport(m,c,t,names,q,obj,b,dofs):
    """Map object-center displacements and tilt back through each loaded wrist."""
    obs=[]
    for r,evt in b["cases"]:
        z=load_episode(b["path"],r)
        order=[z["joint_names"].tolist().index(k)+7 for k in names]
        idx=np.searchsorted(z["time"],t-.000001).clip(0,len(z["time"])-1)
        body=np.c_[z["qpos"][idx,:7],z["qpos"][idx][:,order]]
        o=z["object_pose_wxyz"][idx]
        force=np.linalg.norm(z["object_hand_force"][idx],axis=2)
        support=z["object_environment_contact_force"][idx,2] <= .1*9.81*c["mass_kg"]
        for side in c["active_hands"]:
            j=7*int(side=="right")
            support&=force[:,j:j+7].sum(1)>.1
        support&=(t<=z["time"][-1]+.02)&(o[:,2]-o[0,2]>.01)
        lin=[]
        for row,p in zip(body,o):
            m.pose(row,p,names,collisions=False)
            jac=[]
            for s in c["active_hands"]:
                hand=m.m.body(s+"_wrist_yaw_link").id
                P,A=np.zeros((2,3,m.m.nv))
                mj.mj_jac(m.m,m.d,P,A,m.R.T@(p[:3]-m.t),hand)
                jac.append(np.vstack((m.R@P[:,dofs],m.R@A[:,dofs])))
            lin.append(jac)
        desired=Rotation.from_quat(obj[:,[4,5,6,3]])
        diff=(desired*Rotation.from_quat(o[:,[4,5,6,3]]).inv()).as_rotvec()
        dp=clamp_vec(obj[:,:3]-o[:,:3],.24)
        dr=clamp_vec(diff,.85)
        # The cylinder is yaw symmetric. Keep its axis vertical without
        # undoing the successful rotation about that axis in the fingers.
        if len(c["active_hands"])==1:
            axis=desired.as_matrix()[:,:,2]
            dr=dr-axis*(axis*dr).sum(1,keepdims=True)
        obs.append((np.stack(lin),dp,dr,support.astype(float),o))
    def med(j,s=2.):
        return smooth(np.median(np.stack([u[j] for u in obs]),axis=0),s)
    return med(0),med(1),med(2),med(3,3.),med(4,1.4)


def plan(refs,c,records,manifest,blocks,limits):
    m=RegisteredModel(refs,c)
    t,q,obj,names=m.load()
    timing=measured_grip(records,manifest,c,t,obj)
    k=timing["closure_frame"]
    start,lift=t[k],t[timing["first_lift_frame"]]
    with np.load(records/(c["clip"]+".npz")) as z:
        rec=dict(z)
    release=t[np.flatnonzero(rec["carry"])[-1]]
    off=np.ones_like(t) if release>t[-1]-.4 else fade((release+.56-t)/.51)
    # An isolated lucky lift should not choose a transport strategy for
    # a group that usually fails to acquire the object.
    valid=[s for s in blocks if not s["arms"][:31].any()]
    acquired=[s for s in valid if all(r["complete_episode"] and r["native_pass"]
                   and e["longest_event_s"]>=.5 for r,e in s["cases"])]
    b=min(acquired or valid,key=rank)
    assert b["names"]==names
    arm=b["arms"]
    hand=b["hands"]
    options={"control":(np.zeros_like(arm),np.zeros_like(hand)),"incumbent":(arm,hand)}
    first="transport" if acquired else "contact"
    info=dict(clip=c["clip"],source=b["root"],source_variant=b["variant"],timing=timing,
              active_hands=c["active_hands"],closure_s=float(start),stage=first,
              reliable_groups=len(acquired),source_evidence=[dict(slot=r["slot"],
              lift=e["longest_event_s"],end_m=r["end_error_m"]) for r,e in b["cases"]])
    cols=np.array([i for i,v in enumerate(names[:29]) if v.startswith("waist_") or
            (v.split("_")[0] in c["active_hands"] and any(a in v for a in ["shoulder","elbow","wrist"]))])
    n=len(cols)
    waist=np.array([names[i].startswith("waist_") for i in cols])
    ids=[m.m.joint(names[j]).id for j in cols]
    low,high=m.m.jnt_range[ids].T
    limit=np.where(waist,.198,.398)
    cur=arm[:,cols]
    floor=np.maximum(-limit,low-q[:,cols+7])
    ceil=np.minimum(limit,high-q[:,cols+7])
    def bound(new):
        x=arm.copy()
        x[:,cols]=np.clip(new,floor,ceil)
        x[:31]=0.
        return x

    if acquired:
        J,dp,dr,loaded,actual=transport(m,c,t,names,q,obj,b,m.m.jnt_dofadr[ids])
        info.update(max_center_error_m=float(np.linalg.norm(dp*loaded[:,None],axis=1).max()),
                    peak_tilt_rad=float(np.linalg.norm(dr*loaded[:,None],axis=1).max()))
        # Hold time starts at the first sustained load. A 0.9 s lookahead
        # means changing the *command* at onset can destroy the approach.
        def adjust(gain=1.,turn=.13,waist_gain=.55,delay=.95,lead=.07,vertical=1.,
                   settle=0.,only_tail=False):
            target=dp.copy()
            target[:,2]*=vertical
            # Counter the observed slow drift during the terminal hold,
            # never hold the object itself or extend the evaluation.
            tilt=dr.copy()
            if settle:
                ix=t>=t[-1]-.42
                fixed=actual[ix,:3].mean(0)-actual[:,:3]
                gate=fade((t-t[-1]+.97)/.52)[:,None]
                target+=gate*settle*(fixed-target)
                tilt-=gate*settle*np.mean(tilt[ix],axis=0)
            scale=np.r_[np.ones(3),[turn]*3]
            y=np.c_[target,tilt]*scale
            coef=J*scale[None,None,:,None]
            rhs=np.repeat(y[:,None,:],J.shape[1],axis=1)
            width=np.where(waist,waist_gain,1.)
            lo=np.minimum(0.,np.maximum(floor-cur,-.38)*width)
            hi=np.maximum(0.,np.minimum(ceil-cur,.38)*width)
            x=box_step(coef.reshape(len(t),-1,n),gain*rhs.reshape(len(t),-1),lo,hi,
                       .055*np.where(waist,1.6,1.))
            fit=fit_cubic(t,at_clock(x,t,lead))
            ramp=fade((t-max(start+delay,lift-.11))/.47)
            weight=off*ramp*loaded
            if only_tail:
                weight*=fade((t-t[-1]+1.13)/.60)
            return bound(cur+fit*weight[:,None])
        trials=dict(center=dict(turn=0.),rigid={},soft=dict(gain=.58),firm=dict(gain=1.56),
                 arms_only=dict(waist_gain=0.),combined=dict(waist_gain=1.),
                 combined_high=dict(gain=1.62,waist_gain=1.,vertical=1.24),
                 earlier=dict(delay=.37,lead=.16),upright=dict(turn=.25),
                 vertical=dict(vertical=1.85,turn=.085,waist_gain=1.),
                 level=dict(settle=1.),damp=dict(settle=1.,only_tail=True),
                 damp_high=dict(settle=1.,only_tail=True,gain=1.86),
                 lag=dict(delay=.72,lead=-.04,turn=.09))
        options.update({s:(adjust(**v),hand) for s,v in trials.items()})
    else:
        base,mix,details=approach_samples(m,c,t,rec,obj,names,valid,k)
        info["empirical"]=details
        phase=(fade((t-max(1.,start-1.62))/.81)*off)[:,None]
        options["closest"]=(base["arms"],base["hands"])
        for name,h,s,g in [("rigid",1.,1.,1.),("soft",1.,1.,.65),
                       ("firm",1.,1.,1.62),("vertical",2.3,.9,1.),("lower",2.3,.75,1.6),
                       ("lateral",.5,.86,1.),("arms_only",1.,.86,1.),
                       ("combined",1.,.54,1.26),("firm_vertical",2.2,.48,1.52),
                       ("strong",1.,.33,1.9),("regular",1.,2.1,.96),
                       ("high_regular",2.,1.76,1.37),("patch",1.3,.72,1.32)]:
            raw=mix(h,s,g)[:,cols]
            if name=="arms_only":
                raw[:,waist]=cur[:,waist]
            new=bound(cur+(raw-cur)*phase)
            options[name]=(new,hand if name=="patch" else base["hands"])
    assert len(options)==16
    for a,mot in options.values():
        assert not a[:31].any() and not mot[:31].any() and abs(a).max()<=.4 and abs(mot).max()<=.401
        assert abs(a[:,cols[waist]]).max()<=.2
        assert (np.maximum(low-(q[:,cols+7]+a[:,cols]), q[:,cols+7]+a[:,cols]-high)<.001).all()
    return options,names,info


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("assets","records","output"):
        p.add_argument(f,type=Path)
    p.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run_proposals(a.assets,a.records,a.history,a.output,a.seed,plan,__doc__)
