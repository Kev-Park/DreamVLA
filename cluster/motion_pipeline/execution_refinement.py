"""Revise the first repeatable failure while keeping the physical target fixed.

Derive a grasp, carry or settle intervention from intact repeated executions.
Retain both the original policy command and a repeated positive control. Use
the measured object-relative hand configuration for each active side. Never
choose an individual simulator slot as the parent. Displacements here are
simulation proposals, not edits to the training demonstrations.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from .reference_diagnostics import RegisteredModel,digest
from .coupled_patch import features, box_step, fit_cubic, run_proposals
from .execution_probes import stage, reached
from .grip_clock import measured_grip
from .support_ik import leg_hash
from .carry_refinement import fade, smooth, clamp_vec
from .contact_score import load_episode


def rank(block,focus):
    # Prefer actual contact to closeness in empty space. Penalize early
    # loss, premature tips and impulses. The dense safety audit is a veto
    # for adoption, not a claim that every seed is already feasible.
    values=[]
    for r,e in block["cases"]:
        drift=min(1.,(e["maximum_early_shift_mm"]+e["maximum_early_tilt_deg"])/42.)
        reach=r["preclose"]
        distance=np.mean([u["wrist_error_mm"]+.77*u["orientation_deg"]
                          for u in reach.values()]) if reach else 300.
        complete=len(reach)==len(r["required_hands"]) and r["complete_episode"]
        penalty=(min(2.,max(e["peak_force_N"])/190.)+.08*(not r["native_pass"]))
        score=(.50*float(e["first_all_contact_s"] is not None)+.65*r["grasp_window_contact"]
                +1.38*min(1.,e["longest_event_s"]/.85)+.54*e["mean_patch_recall"]
                -.36*drift-.28*penalty-1.8*(not complete)-distance/150.)
        if focus=="transport":
            score+=5.2*r["carry_joint"]+.75*r["carry_contact"]-1.38*min(1.,r["end_error_m"]/.21)
            score+=.68*r["end_mechanism"]+1.2*reached(r)
        values.append(float(score))
    return float(np.mean(values)-.32*np.std(values))


def certificate(clip,b,legs):
    ids=b["arms"][:,legs]
    if not ids.any():
        return dict(max_position_mm=0.,max_rotation_rad=0.,leg_sha256=leg_hash(ids),
                    peak_virtual_translation_mm=0.,max_leg_change_rad=0.)
    doc=json.loads((b["path"]/"report.json").read_text())
    p=Path(doc["study"]["command_bank"]["path"])
    assert digest(p)==doc["command_bank_sha256"]
    row,=[r for r in json.loads(p.read_text())["clips"] if r["clip"]==clip]
    proof=row["support_ik"][b["variant"]]
    assert proof["leg_sha256"]==leg_hash(ids)
    return dict(leg_sha256=leg_hash(ids),source_bank_sha256=digest(p),
                source_variant=b["variant"],**{k:proof[k] for k in (
               "max_position_mm","max_rotation_rad","peak_virtual_translation_mm","max_leg_change_rad")})


def hold_clock(t,lift,quiet,anchor,approach=1.):
    """Monotone Hermite ease to a stationary encoder cue with an immutable timeout."""
    stop=t[-1]-quiet
    limit=t[-1]-anchor
    begin=max(lift+.10,stop-approach)
    assert lift<begin<stop<t[-1] and stop<=limit<=t[-1]
    u=((t-begin)/(stop-begin)).clip(0.,1.)
    y=begin+fade(u)*(limit-begin)+u*(u-1)**2*(stop-begin)
    y[t<begin]=t[t<begin]
    assert np.min(np.diff(y))>=-1.e-8 and np.max(np.diff(y))<.10
    return y


def revise(refs,c,records,manifest,blocks,limits):
    m=RegisteredModel(refs,c)
    t,q,obj,names=m.load()
    b=next(r for r in blocks if r["variant"]=="incumbent")
    decision=stage(b)
    assert all(x["names"]==names for x in blocks)
    timing=measured_grip(records,manifest,c,t,obj)
    k=timing["closure_frame"]
    onset=t[k]
    lift=t[timing["first_lift_frame"]]
    sides=c["active_hands"]
    legs=[i for i,n in enumerate(names[:29]) if any(j in n for j in ("hip_","knee_","ankle_"))]
    assert len(legs)==12
    with np.load(refs/c["reference"]) as z:
        drive=z["finger_joint_positions"].astype(float)
        assert names[29:]==list(z["finger_joint_names"])==limits["names"]
    with np.load(records/(c["clip"]+".npz")) as z:
        rec=dict(z)
    lower,upper=[np.array(limits[name]) for name in ("lower","upper")]
    hard=m.m.jnt_range[[m.m.joint(n).id for n in names[29:]]]
    active_digits=np.array([name.split("_")[0] in sides for name in names[29:]],dtype=bool)
    def bound(x,original):
        # Open neutral digits can legitimately lie on a hard stop outside
        # the drive's soft target band. Leave untouched channels identical.
        changed=active_digits[None,:] & (abs(x-original)>1e-8)
        target=np.clip(np.clip(x,-.399,.399)+drive,lower,upper)-drive
        return np.where(changed,target,original)
    ctrl=dict(b,arms=np.zeros_like(b["arms"]),hands=np.zeros_like(b["hands"]))
    safe,=[p for p in blocks if p["variant"]=="shield"]
    # Exclude aborted records and avoid conflating distinct policies or clips.
    eligible=[p for p in blocks if p["variant"]!="control" and len(p["cases"])>=2 and
          all(r["complete_episode"] and len(r["preclose"])==len(sides) for r,e in p["cases"])]
    best=max(eligible,key=lambda x:rank(x,decision)) if decision!="settle" else b
    report=dict(clip=c["clip"],stage=decision,timing=timing,source=best["root"],
             source_variant=best["variant"],source_episodes=[r["data_sha256"] for r,e in best["cases"]],
             support_ik={},parameters={},settle_time_s={},active_hands=sides,
             eligible_scores={x["root"]+"/"+x["variant"]:rank(x,decision) for x in eligible})
    opts={}
    joint_range=m.m.jnt_range[[m.m.joint(n).id for n in names[:29]]]
    waist=np.array([n.startswith("waist_") for n in names[:29]])
    def save(key,parent,a=None,h=None,**kw):
        if a is None:
            a=parent["arms"]
        if h is None:
            h=parent["hands"]
        assert np.isfinite(a).all() and np.isfinite(h).all()
        assert not a[:4].any() and not h[:31].any()
        assert abs(a).max()<=.400001 and abs(a[:,waist]).max()<=.2 and abs(h).max()<=.401
        assert np.array_equal(a[:,legs],parent["arms"][:,legs])
        assert (q[:,7:36]+a>=joint_range[:,0]-.001).all() and (q[:,7:36]+a<=joint_range[:,1]+.001).all()
        assert (drive+h>=hard[:,0]-1.e-6).all() and (drive+h<=hard[:,1]+1.e-6).all()
        changed=abs(h-parent["hands"])>1.e-8
        assert not changed[:,~active_digits].any()
        assert not (changed & ((drive+h<lower-1.e-6)|(drive+h>upper+1.e-6))).any()
        report["support_ik"][key]=certificate(c["clip"],parent,legs)
        opts[key]=(a,h)
        report["parameters"][key]=kw
    save("control",ctrl)
    save("incumbent",b)
    if decision=="settle":
        # Vary only the command's approach to a final pose already present
        # in the demonstrated motion. The robot still has to brake under load.
        assert not b["arms"][:,legs].any() and not safe["arms"][:,legs].any()
        def add(key,quiet,anchor,mix=0.,duration=1.,drive_hold=True):
            clock=hold_clock(t,lift,quiet,anchor,duration)
            a=b["arms"]+(safe["arms"]-b["arms"])*mix
            h=b["hands"].copy()
            if drive_hold:
                held=np.stack([np.interp(clock,t,col) for col in (drive+h).T],axis=1)
                on=abs(clock-t)>1.e-7
                h[on]=bound(held-drive,h)[on]
            report["settle_time_s"][key]=clock.tolist()
            j=int(np.argmin(abs(t-clock[-1])))
            save(key,b,a,h,quiet=quiet,anchor=anchor,mix=mix,duration=duration,
                 finish_target_delta_mm=float(1000*np.linalg.norm(obj[j,:3]-obj[-1,:3])),
                 drive_hold=drive_hold)
        add("short",.72,.04)
        add("still",.96,.04)
        add("long",1.18,.04,duration=1.08)
        add("slow",1.10,.38,duration=1.24)
        add("early",1.12,.78,duration=1.1)
        add("coast",.86,.68)
        add("natural",1.,.15,drive_hold=False)
        add("blend",.90,.09,.42)
        add("guard",.94,.04,1.)
        add("wide",1.12,.07,1.,duration=1.06)
        add("soft",.87,.25,.78)
        add("protect",1.,.46,1.)
        add("rest",1.17,.18,.87,duration=1.11)
        add("elbow",1.05,.58,.66)
    else:
        cols=np.array([i for i,n in enumerate(names[:29]) if any(
            n.startswith(s+"_") for s in sides) and any(k in n for k in ("wrist","shoulder","elbow"))])
        assert len(cols)==7*len(sides)
        dofs=m.m.jnt_dofadr[[m.m.joint(names[i]).id for i in cols]]
        err,J,_,_=features(m,c,t,names,q,obj,rec,best,cols,dofs)
        current=best["arms"].astype(float)
        base=best["hands"].astype(float)
        lo=np.maximum(-.399,joint_range[cols,0]-q[:,cols+7])-current[:,cols]
        hi=np.minimum(.399,joint_range[cols,1]-q[:,cols+7])-current[:,cols]
        # Measure relative to the whole grasp. A near wrist can coexist
        # with a missed palm. A global translation can coexist with tilt.
        average=err[:,:,:7].mean(2,keepdims=True)
        variance=err[:,:,:7]-average
        end=t[np.flatnonzero(rec["carry"])[-1]]
        decay=1. if end>t[-1]-.3 else fade((end+.50-t)/.56)
        close=fade((t-onset+.57)/.50)
        load=fade((t-lift-.10)/.49)
        phase=fade((t-max(1.16,onset-1.17))/.72)*decay
        forward=obj[:,:3]-q[:,:3]
        forward[:,2]=0.
        forward=forward/np.maximum(.2,np.linalg.norm(forward,axis=1,keepdims=True))
        push=load*fade((lift+2.-t)/.91)
        if decision=="transport":
            # Correct the measured payload instead of forcing the wrist to
            # its nominal pose if the live grasp has shifted. Ignore drops.
            errors=[]
            for r,e in best["cases"]:
                if not e["full_event"] or not r["end_mechanism"]:
                    continue
                z=load_episode(best["path"],r)
                live=np.stack([np.interp(t,z["time"],v) for v in z["object_pose_wxyz"][:,:3].T],1)
                errors.append(obj[:,:3]-live)
            if errors:
                payload=smooth(np.median(errors,axis=0),3.)
                average=.22*average+.78*clamp_vec(payload,.16)[:,None,None,:]
        def add(key,amount=.8,spread=.86,depth=0.,roll=1.,pushout=0.,advance=0.,
                near=1.,load_gain=.64,squeeze=0.,fingershift=0.,regular=.076):
            target=err.copy()
            target[:,:,:7]=average+variance*spread
            target[:,:,:7,2]*=roll
            target[:,:,:7,2]+=depth*close[:,None,None]
            target[:,:,:7]+=pushout*(push[:,None]*forward)[:,None,None,:]
            if squeeze and len(sides)==2:
                # Aim inward along the demonstrated line between the hands.
                from scipy.spatial.transform import Rotation
                span=rec["wrist_xyz"][:,0]-rec["wrist_xyz"][:,1]
                bimanual=Rotation.from_quat(obj[:,[4,5,6,3]]).apply(span)
                bimanual/=np.maximum(.06,np.linalg.norm(bimanual,axis=1,keepdims=True))
                target[:,0,:7]-=(squeeze*close[:,None]*bimanual)[:,None]
                target[:,1,:7]+=(squeeze*close[:,None]*bimanual)[:,None]
            weights=np.array([.63,.77,.77,.77,1.18,1.18,1.18,.29])
            rhs=(target*weights[None,None,:,None]).reshape(len(t),-1)
            B=(J*weights[None,None,:,None,None]).reshape(len(t),-1,len(cols))
            # No cross-arm coupling or posture feedback for this pass.
            val=box_step(B,rhs*amount,np.maximum(-.32,lo),np.minimum(.32,hi),np.full(len(cols),regular))
            if decision=="acquire":
                gate=phase*(near*(1-load)+load_gain*load)
            else:
                gate=phase*fade((t-onset-.38)/.51)
            delta=fit_cubic(t,val*gate[:,None])
            if advance:
                delta=np.stack([np.interp(t+advance,t,v) for v in delta.T],axis=1)
            delta[t<=1.]=0.
            a=current.copy()
            a[:,cols]+=np.clip(delta,lo,hi)
            a[:4]=0.
            h=base.copy()
            if fingershift:
                shifted=np.stack([np.interp(t+fingershift,t,v) for v in (drive+h).T],axis=1)
                h=bound(h+(shifted-drive-h)*phase[:,None],base)
                h[t<=1.]=0.
            save(key,best,a,h,amount=amount,spread=spread,depth=depth,vertical_weight=roll,
                 pushout=pushout,advance=advance,near=near,load_gain=load_gain,squeeze=squeeze,
                 fingershift=fingershift,regular=regular)
        save("selected",best)
        add("align")
        add("soft",.38)
        add("firm",1.42,regular=.065)
        add("level",.84,roll=1.77)
        add("lead",.81,advance=.16)
        add("advance",1.12,advance=.26,roll=1.32)
        add("reach",.72,pushout=.088,load_gain=1.)
        add("under",.72,depth=-.032,roll=.69,pushout=.063)
        add("past",1.25,roll=1.2,pushout=.105,advance=.13)
        add("patch",1.14,spread=1.95,load_gain=1.)
        add("grip",.66,spread=.64,squeeze=.032,depth=-.011,fingershift=.105)
        add("later",.77,squeeze=.026,fingershift=-.102)
        add("keep",1.45,spread=.46,near=.74,load_gain=1.44,pushout=.086)
    assert len(opts)==16
    return opts,names,report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("assets","records","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    p.add_argument("--seed",type=int,required=True)
    args=p.parse_args()
    run_proposals(args.assets,args.records,args.history,args.output,args.seed,revise,__doc__,early_ramp=True)
