"""Search a small family of camera, clearance and contact corrections.

The same protocol processes every clip. Infer the current bottleneck from a
replicated baseline, set up joint-space directions from free executions,
then evaluate smooth combinations. A command-space fit is deliberately
distinct from the demonstrated physical trajectory. Never move the actor,
the payload, the clock for scoring or the collision geometry.
"""
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.spatial.transform import Rotation

from .camera_reach import camera_targets
from .carry_refinement import clamp_vec, fade, smooth
from .coupled_patch import box_step, fit_cubic, run_proposals, features
from .execution_probes import core, stage, reached
from .execution_refinement import certificate, hold_clock
from .grip_clock import measured_grip
from .reference_diagnostics import RegisteredModel, digest


def priority(b,goal):
    # Only used for the local expansion centre. A single fortuitous
    # simulator slot cannot be selected separately from its repeats.
    scores=[]
    for r,e in b["cases"]:
        v=2.*min(1.,e["longest_event_s"]/1.4)+4.*r["carry_joint"]
        v+=1.3*r["carry_contact"]+.3*r["grasp_window_contact"]
        if goal=="acquire":
            v=2.2*min(1.,e["longest_event_s"]/.8)+.9*r["carry_joint"]+.6*e["mean_patch_recall"]
            v+=.36*float(e["first_all_contact_s"] is not None)+.8*e["full_event"]
        else:
            v+=2.*reached(r)+2.2*r["task_pass"]-1.3*min(1.,r["end_error_m"]/.2)
        v+=.8*r["complete_episode"]+.15*r["native_pass"]
        scores.append(float(v))
    return float(np.mean(scores)-.19*np.std(scores))


def directions(model,c,t,names,q,obj,b,record,ids,pos,grasp,lift):
    """Collect a basis in measured, rather than requested, configurations."""
    S=c["active_hands"]
    meas=core(model,c,t,names,b,ids)
    n=len(t)
    h=len(pos)
    bounds=np.full((n,h),.36)
    def solve(J,res,ridge=.069):
        v=box_step(J.reshape(n,-1,h),res.reshape(n,-1),-bounds,bounds,np.full(h,ridge))
        return fit_cubic(t,v)

    clock=fade((t-.10)/.22)
    free=clock*fade((grasp-.46-t)/.63)
    before=fade((t-grasp+1.21)/.62)
    z=np.array([0.,0.,1.])
    local=Rotation.from_quat(meas["q"][:,[4,5,6,3]]).as_matrix()
    forward=local[:,:,0]
    target=clamp_vec(obj[:,:3]-meas["o"][:,:3],.14)
    lateral=meas["outward"]
    W,E=meas["wrists"],meas["elbows"]
    eye,R,K,human=camera_targets(model.references,c,t)
    # Estimate a vertical image correction at measured depth, independent
    # of sideways compensation for differences in arm span.
    points=[]
    distal=[]
    wrists=[model.m.body(s+"_wrist_yaw_link").id for s in ("left","right")]
    indices=[[model.m.body(s+"_hand_"+digit+"_1_link").id for digit in ("index","middle")]
             for s in ("left","right")]
    for a,o in zip(meas["q"],meas["o"]):
        model.pose(a,o,names,collisions=False)
        points.append(model.d.xpos[wrists]@model.R.T+model.t)
        distal.append(model.d.xpos[indices].mean(1)@model.R.T+model.t)
    uv=(np.asarray(points)-eye)@R@K.T
    error=uv[:,:,1]/uv[:,:,2]-human[:,:,1][:,[20,21]]
    vertical=smooth(np.clip(error*uv[:,:,2]/K[1,1],-.11,.14))
    idle=np.zeros((n,h))
    arc=idle.copy()
    level=idle.copy()
    tuck=idle.copy()
    wide=idle.copy()
    push=idle.copy()
    axes=np.zeros((3,n,h))
    transfer=idle.copy()
    offset=idle.copy()
    attitude=idle.copy()
    compress=idle.copy()
    if len(S)==2:
        # Follow the demonstrated line between the two grasp frames even
        # as the hands move above the feet and rotate with the payload.
        axis=record["wrist_xyz"][:,0]-record["wrist_xyz"][:,1]
        span=Rotation.from_quat(obj[:,[4,5,6,3]]).apply(axis)
        span/=np.maximum(.06,np.linalg.norm(span,axis=1,keepdims=True))
    for j,s in enumerate(("left","right")):
        is_active=s in S
        J=W[:,j]
        if is_active:
            kin=meas["J"][:,S.index(s)]
            A=np.concatenate([J,E[:,j]*.38,kin[:,3:]*.073],axis=1)
            def reach(d,elbow=None):
                if elbow is None:
                    elbow=.38*d
                return solve(A,np.c_[d,.38*elbow,np.zeros((n,3))])
            # Displace forearm on the free side of the body. Use the
            # changing pelvis frame even on a deep reach.
            wide+=reach(lateral[:,j]*.065,lateral[:,j]*.079)
            push+=reach(forward*.059,forward*.032)
            arc+=reach(vertical[:,j,None]*z)
            offset+=reach(np.broadcast_to(z*.088,(n,3)))
            # A raised wrist can still drag vertically hanging fingers.
            # Express the lever at the measured distal phalanges in world
            # coordinates, then lift those links without flexing the digits.
            lever=(np.asarray(distal)-np.asarray(points))[:,j]
            pad_jac=J+np.cross(kin[:,3:].transpose(0,2,1),lever[:,None,:]).transpose(0,2,1)
            dy=np.clip(-lever[:,2]-.014,0.,.123)
            level+=solve(np.concatenate([pad_jac,J*.78,E[:,j]*.29],axis=1),
                         np.c_[z*(dy+.023)[:,None],z*np.full((n,1),.023)*.78,
                               np.zeros((n,3))],.045)
            tuck+=reach(-forward*.04+z*.04)
            for a,axis in enumerate(np.eye(3)):
                axes[a]+=reach(np.broadcast_to(.07*axis,(n,3)))
            if len(S)==2:
                compress+=reach(span*(2*j-1)*.022)
            # The carried object's measured velocity and load remain free.
            # This is a linearized target, never a fixed grasp transform.
            D=meas["P"][:,S.index(s)]
            transfer+=solve(np.concatenate((D[:,:3],D[:,3:]*.112),1),
                            np.c_[smooth(target),np.zeros((n,3))])
            # Allow the elbow to swing out while preserving the end frame.
            attitude+=solve(np.concatenate([kin[:,:3],kin[:,3:]*.12,E[:,j]*.55],axis=1),
                          np.c_[np.zeros((n,6)),lateral[:,j]*.055*.55],.038)
        else:
            idle+=solve(np.concatenate([J,E[:,j]*.68],axis=1),
                        np.c_[lateral[:,j]*.073,lateral[:,j]*.026])
    # Preserve intended load-bearing pads, especially with two hands.
    err,D,_,valid=features(model,c,t,names,q,obj,record,b,pos,model.m.jnt_dofadr[ids])
    wt=np.array([.56,.53,.53,.53,1.24,1.24,1.24,.21])
    grasp_prior=solve(D*wt[None,None,:,None,None],err*wt[None,None,:,None],.093)
    # Separate projected surface-normal displacements from the regular
    # alternatives. Deep intersections can give the wrong outward sign.
    a=meas["avoid"]
    length=maximum_filter1d(np.linalg.norm(a,axis=-1),size=13,mode="nearest")
    a=smooth(a,3.)
    a*=np.minimum(2.,length/np.maximum(.02,np.linalg.norm(a,axis=-1)))[:,None]
    normal=fit_cubic(t,a)
    corridor=clock*fade((grasp-.24-t)/.59)
    post=fade((t-max(grasp+.38,lift-.21))/.54)
    window=fade((t-grasp+1.08)/.73)*fade((lift+.83-t)/.64)
    grip=fade((t-grasp+1.17)/.69)*(1.-.45*post)
    end=t[np.flatnonzero(record["carry"])[-1]]
    lift_window=post*fade((end+.46-t)/.62) if end<t[-1]-.35 else post
    # Anticipate actuation latency without moving the scoring clock.
    def lead(x,dt=.11):
        return np.column_stack([np.interp(t+dt,t,y) for y in x.T])
    def place(x,a):
        return lead(x*a[:,None])*clock[:,None]
    basis={
        "idle":place(idle,clock),
        "free_side":place(idle,window),
        "rise":place(arc,free),
        "level":place(level,free*fade((t-grasp+2.88)/.67)),
        "tuck":place(tuck,free*fade((t-grasp+2.88)/.67)),
        "high":place(offset,free*before+free*fade((t-grasp+2.55)/.67)*(1.-before)),
        "open":place(wide,corridor),
        "outer":place(wide,lift_window),
        "away":place(push,lift_window),
        "elbow":place(attitude,clock),
        "project":place(normal,clock*(1.-window)+window*.10),
        "pose":place(grasp_prior,grip*valid),
        "inside":place(wide,window),
        "height":place(offset,window),
        "lift":place(offset,lift_window),
        "extend":place(push,window),
        "payload":place(transfer,lift_window)
    }
    for sign,x in zip("xyz",axes):
        basis["capture_"+sign]=place(x,window)
        basis["hold_"+sign]=place(x,lift_window)
    if len(S)==2:
        basis["span"]=place(compress,lift_window)
        basis["seat"]=place(compress,window)
        basis["retain"]=place(compress,lift_window*fade((t-lift-.66)/.56))
    summary=dict(measured_slot=int(meas["rep"]),measured_sha256=meas["rep_sha"],
          conflicts=meas["conflicts"],directions={key:float(abs(v).max()) for key,v in basis.items()})
    return basis,summary

def pilot(goal):
    """Thirteen initial combinations per goal plus three repeated controls."""
    if goal=="settle":
        # The early and late clearance envelopes must not move together.
        # Release an idle arm independently of the moving grasp.
        centre=dict(start=.89,stop=.64,arc=.80,idle=.28,away=.37,
                    elbow=.22,quiet=1.02,anchor=.60)
        edits=[{},dict(start=.72),dict(start=1.,idle=.08),
            dict(away=.68,stop=.35,anchor=.69,quiet=.88),
            dict(away=.56,outer=.28,elbow=.12,idle=.60),
            dict(away=.24,outer=-.12,project=.55,idle=.48),
            dict(away=.12,stop=.77,idle=.42,anchor=.33),
            dict(away=.38,start=.79,idle=.72,quiet=.94,anchor=.22),
            dict(idle=.39,high=.95,away=.38,stop=.48),
            dict(idle=.11,high=1.60,elbow=-.07,quiet=.88,anchor=.71),
            dict(arc=1.36,rise=.89,stop=.43,away=.62),
            dict(start=.74,high=.60,open=.25,idle=.30,outer=.12),
            dict(start=.95,high=1.02,away=.21,outer=.14,project=.27)]
    elif goal=="transport":
        centre=dict(start=.72,stop=.21,arc=.26,idle=.51,outer=.20,
                    away=.82,elbow=.18,open=.32,payload=.55)
        edits=[{},dict(away=1.66,outer=.58),dict(away=1.97,payload=0.),
           dict(away=.21,project=.84),dict(start=.42,project=.51,payload=1.45),
           dict(away=.45,outer=1.25,payload=1.06),dict(inside=.23,height=.35),
           dict(start=.16,stop=0.,open=0.,away=1.44,outer=.5,lift=.52),
           dict(start=0.,arc=0.,open=0.,inside=.12,elbow=.06,idle=.25,away=2.15),
           dict(away=1.12,outer=.48,extend=.61,inside=.34,payload=.85),
           dict(away=1.85,outer=-.36,open=.58,lift=-.39),
           dict(away=.0,stop=.06,open=.56,elbow=.82,payload=1.8),
           dict(start=.18,open=.08,elbow=.0,away=.97,payload=1.85,lift=.84)]
    else:
        centre=dict(start=.62,stop=.0,open=.49,away=.78,
                    elbow=.12,extend=.28,pose=.26,inside=-.23)
        edits=[{},dict(extend=.95,away=1.26),dict(height=-.59,extend=.84),
            dict(inside=-.46,height=-.27),dict(elbow=.63,extend=.0,inside=.0),
            dict(extend=-.35,height=.29,pose=.70),dict(open=.16,start=.06,height=-.28),
            dict(extend=.47,pose=.87,inside=.0,height=-.29),
            dict(extend=.82,inside=.28,pose=.55),
            dict(away=2.,project=.42,inside=-.1,height=-.1),
            dict(away=1.74,payload=.64,pose=.0,extend=0.,inside=0.),
            dict(start=.86,open=.94,extend=.0,pose=.0,inside=.0),
            dict(away=1.04,elbow=-.24,pose=.77,inside=-.35)]
    assert len(edits)==13
    return {"trial%02d"%i:dict(centre,**p) for i,p in enumerate(edits)}


def fit(refs,c,records,manifest,blocks,limits,custom=None):
    m=RegisteredModel(refs,c)
    t,q,obj,names=m.load()
    assert all(p["names"]==names for p in blocks)
    group=blocks[0]["root"]
    cases={p["variant"]:p for p in blocks if p["root"]==group}
    parent=cases["incumbent"]
    ctrl=cases["control"]
    goal=stage(parent)
    timing=measured_grip(records,manifest,c,t,obj)
    grasp=t[timing["closure_frame"]]
    lift=t[timing["first_lift_frame"]]
    eligible=[b for k,b in cases.items() if k!="control" and len(b["cases"])>=2 and
        all(r["duration_s"]>lift+.15 for r,e in b["cases"])]
    best=max(eligible,key=lambda b:priority(b,goal))
    approach,=[p for p in blocks if p["variant"]=="both2"]
    camera,=[p for p in blocks if p["variant"]=="shield"]
    with np.load(records/(c["clip"]+".npz")) as f:
        rec=dict(f)
    cols=np.array([i for i,n in enumerate(names[:29]) if any(s in n for s in
                                                     ("wrist","elbow","shoulder"))])
    legs=[i for i,n in enumerate(names[:29]) if any(s in n for s in ("knee_","hip_","ankle_"))]
    assert len(cols)==14 and len(legs)==12
    ids=np.array([m.m.joint(names[i]).id for i in cols])
    low,high=m.m.jnt_range[ids].T
    lo=np.maximum(-.399,low-q[:,cols+7])
    hi=np.minimum(.399,high-q[:,cols+7])
    dirs,details=directions(m,c,t,names,q,obj,best,rec,ids,cols,grasp,lift)
    # The previous collision probe and camera adjustment share a paired
    # baseline. Isolate their effects as independent time-local directions.
    same=[b for b in blocks if b["variant"]=="incumbent" and b["root"]!=group]
    assert same and all(np.array_equal(b["arms"],parent["arms"]) for b in same)
    reach=fade((grasp-1.11-t)/.62)
    leave=fade((t-max(grasp+.69,lift+.22))/.70)
    change=approach["arms"][:,cols]-parent["arms"][:,cols]
    dirs["start"]=reach[:,None]*change
    dirs["stop"]=leave[:,None]*change
    dirs["arc"]=camera["arms"][:,cols]-parent["arms"][:,cols]-.88*dirs["start"]-.57*dirs["stop"]
    info=dict(clip=c["clip"],active_hands=c["active_hands"],stage=goal,timing=timing,
             source=best["root"],source_variant=best["variant"],
             source_episodes=[r["data_sha256"] for r,e in best["cases"]],
             priorities={b["variant"]:priority(b,goal) for b in eligible},
             support_ik={},parameters={},settle_time_s={},**details)
    with np.load(refs/c["reference"]) as z:
        drive=z["finger_joint_positions"]
        assert list(z["finger_joint_names"])==names[29:]==limits["names"]
    hard=m.m.jnt_range[[m.m.joint(n).id for n in names[29:]]]
    lower,upper=[np.asarray(limits[n]) for n in ("lower","upper")]
    active=rec["carry"].astype(bool)
    finish=t[np.flatnonzero(active)[-1]]
    close_gate=fade((t-lift+.09)/.39)
    if finish<t[-1]-.55:
        close_gate*=fade((finish+.30-t)/.50)
    closing=np.zeros(14)
    for i,n in enumerate(names[29:]):
        side,_,digit,part,_=n.split("_")
        if side not in c["active_hands"] or digit=="thumb":
            continue
        j=rec["body_names"].tolist().index(f"{side}_hand_{digit}_1_link")
        # Use only the digits that bore load in the calibrated witness.
        if rec["contact_fraction"][active,j].mean()>=.25:
            closing[i]=(1. if side=="right" else -1.)*(.60 if part=="0" else 1.)
    info["hook_drive_factors"]=closing.tolist()
    opts={}
    def save(k,p,a=None,h=None,warp=None,params=None):
        if a is None:
            a=p["arms"]
        if h is None:
            h=p["hands"]
        assert not a[:4].any() and not h[:31].any()
        assert np.isfinite(a).all() and np.isfinite(h).all()
        assert np.array_equal(p["arms"][:,legs],a[:,legs])
        assert abs(a).max()<=.4 and abs(h).max()<=.401
        assert (drive+h>=hard[:,0]-1.e-6).all() and (drive+h<=hard[:,1]+1.e-6).all()
        assert (q[:,cols+7]+a[:,cols]>=low-.001).all() and (q[:,cols+7]+a[:,cols]<=high+.001).all()
        info["support_ik"][k]=certificate(c["clip"],p,legs)
        if warp is not None:
            assert not a[:,legs].any()
            info["settle_time_s"][k]=np.asarray(warp).tolist()
        info["parameters"][k]=params
        opts[k]=(a,h)

    save("control",ctrl)
    save("incumbent",parent)
    meta=json.loads((best["path"]/"report.json").read_text())
    bank=Path(meta["study"]["command_bank"]["path"])
    assert digest(bank)==meta["command_bank_sha256"]
    row,=[r for r in json.loads(bank.read_text())["clips"] if r["clip"]==c["clip"]]
    save("replay",best,warp=row.get("settle_time_s",{}).get(best["variant"]))
    # In the settle branch use the unwarped source of the earlier sweep.
    # This avoids stretching twice or combining conflicting digit clocks.
    base=parent if goal=="settle" else best
    designs=pilot(goal) if custom is None else custom[c["clip"]]
    assert len(designs)==13
    for k,x in designs.items():
        assert k not in opts and set(x)<=set(dirs)|{"quiet","anchor","hook"}
        assert all(np.isfinite(v) and abs(v)<=3. for v in x.values())
        a=base["arms"].astype(float)
        delta=sum(v*x.get(label,0.) for label,v in dirs.items())
        a[:,cols]=np.clip(a[:,cols]+delta,lo,hi)
        a[:4]=0.
        warp=None
        if goal=="settle":
            warp=hold_clock(t,lift,x["quiet"],x["anchor"],1.04)
        h=base["hands"]
        if x.get("hook"):
            assert abs(x["hook"])<=.20 and closing.any()
            change=close_gate[:,None]*closing[None,:]*x["hook"]
            target=np.clip(drive+np.clip(h+change,-.399,.399),lower,upper)
            h=np.where(abs(change)>1.e-7,target-drive,h)
        save(k,base,a=a,h=h,warp=warp,params=x)
    return opts,names,info


def run(assets,records,history,output,seed,design):
    custom=None
    method=__doc__
    if design:
        doc=json.loads(design.read_text())
        assert doc["complete"] and doc["source_jobs"]==[j.name for j,e in history]
        custom=doc["choices"]
        method+="\nProposal design SHA256 "+digest(design)
    def propose(*args):
        return fit(*args,custom=custom)
    run_proposals(assets,records,history,output,seed,propose,method,early_ramp=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("assets","records","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--design",type=Path)
    run(**vars(parser.parse_args()))
