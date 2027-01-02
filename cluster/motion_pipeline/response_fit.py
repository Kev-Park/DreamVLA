"""Estimate a regularized command update from controlled physical replays.

Interventions come in positive / negative pairs with identical replica
assignments. Responses are measured on actual robot and object states. The
median difference across each pair is a local sensitivity, not a guarantee.
Detect nonlinearity, penalize untrustworthy directions and send every proposed
change back to the original simulator for verification. Do not fit a policy.
"""
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation
from .contact_score import load_episode
from .coupled_patch import run_proposals
from .reference_diagnostics import RegisteredModel, digest
from .grip_clock import measured_grip


def clock_features(z, labels, t, obj, rec, sides, start, lift, focus):
    """Measure the same anchors, on the demonstration clock, in every trial."""
    if focus=="acquire":
        times=start+np.array([-.32,-.21,-.10,0.,.075,.14])
        strength=np.array([.45,.68,1.,1.,.9,.56])
    elif focus=="transport":
        times=np.linspace(max(start+.94,lift+.54),t[-1],13)
        strength=np.linspace(.69,1.,len(times))
    else:
        times=np.arange(-.70,.001,.05)+t[-1]
        strength=np.clip((times-t[-1]+.85)/.32,.25,1.)
    active=(times<=z["time"][-1]+.02).astype(float)
    frames=np.argmin(abs(t[:,None]-times),axis=0)
    clock=z["time"][z["native_link_index"]]
    joint_positions=z["native_link_position"]
    # Traces record links at 20 Hz and the object at 200 Hz.
    def sample(ts, x):
        return np.stack([np.interp(times,ts,col) for col in x.T],axis=1)
    hand=[]
    for side in sides:
        for pad in ("thumb_2","index_1","middle_1"):
            key=f"{side}_hand_{pad}_link"
            idx=labels.index(key)
            v=sample(clock,joint_positions[:,idx])
            goal=rec["object_local_xyz"][frames,rec["body_names"].tolist().index(key)]
            goal=Rotation.from_quat(obj[frames][:,[4,5,6,3]]).apply(goal)+obj[frames,:3]
            hand.append(v-goal)
    h=np.stack(hand,axis=1)
    tip=h.mean(1)
    spread=(h-tip[:,None]).reshape(len(h),-1)/np.sqrt(len(hand))
    pad=np.c_[tip,spread]
    o=z["object_pose_wxyz"]
    R=Rotation.from_quat(o[:,[4,5,6,3]])
    center=sample(z["time"],o[:,:3])
    axes=sample(z["time"],R.as_matrix()[:,:,2])
    up=Rotation.from_quat(obj[frames][:,[4,5,6,3]]).as_matrix()[:,:,2]
    goal=obj[frames,:3].copy()
    if focus=="settle":
        # Demand a quiet end within the original target tolerance. No
        # change to reference states, acquisition or scoring boundaries.
        goal[times>t[-1]-.56]=obj[-1,:3]
    carried=np.c_[center-goal,(axes-up)*.13]
    if focus=="acquire":
        return dict(hand=pad.clip(-.22,.22),obj=np.zeros_like(carried),valid=active,weight=strength)
    return dict(hand=pad.clip(-.24,.24),obj=carried.clip(-.24,.24),valid=active,weight=strength)


def features(samples,focus,hand_fraction,drift):
    """Position residuals and terminal or common hand motion residuals, in metres."""
    h=samples["hand"].copy()
    o=samples["obj"].copy()
    if focus=="acquire":
        h[:,3:]*=hand_fraction
        data=h
    else:
        data=np.c_[h*hand_fraction,o]
    scaled=samples["weight"][:,None]*data
    if focus=="settle":
        # Include position spread as well as differences, so a constant
        # bias in bottle angle need not defeat a motionless grip.
        p=data[-10:]-data[-10:].mean(0)
        spread=np.diff(p,axis=0)
        return np.concatenate(((.4*scaled).ravel(),(drift*p).ravel(),(drift*1.1*spread).ravel()))
    return np.r_[scaled.ravel(),(drift*.38*np.diff(data,axis=0)).ravel()]


def lookup(path):
    d=json.loads((path/"results"/"report.json").read_text())
    spec=d["study"]["command_bank"]
    bank=Path(spec["path"])
    assert digest(bank)==spec["sha256"]
    return d["native_link_names"],json.loads(bank.read_text())


def solve(refs,c,records,manifest,blocks,order,meta):
    m=RegisteredModel(refs,c)
    t,q,obj,names=m.load()
    timing=measured_grip(records,manifest,c,t,obj)
    side=c["active_hands"]
    clip=c["clip"]
    ac=t[timing["closure_frame"]]
    lift=t[timing["first_lift_frame"]]
    info=[]
    for job in order:
        labels,bank=meta[job]
        s,=[x for x in bank["clips"] if x["clip"]==clip]
        info.append(s)
    a,b=info
    assert a["mode"]=="plus" and b["mode"]=="minus"
    assert a["stage"]==b["stage"] and a["variants"]==b["variants"]
    assert a["measured_sha256"]==b["measured_sha256"]
    assert a["timing"]==b["timing"]==timing and a["proposals"].keys()==b["proposals"].keys()
    kind=a["stage"]
    keys=list(a["proposals"])
    assert len(keys)==14
    base,=[x for x in blocks if x["root"]==order[0] and x["variant"]=="incumbent"]
    baselines=[x for x in blocks if x["variant"]=="incumbent"]
    assert len(baselines)==2
    assert all(np.array_equal(x["arms"],base["arms"]) for x in baselines)
    assert all(np.array_equal(x["hands"],base["hands"]) for x in baselines)
    with np.load(records/(clip+".npz")) as data:
        rec=dict(data)
    vectors, repeats, details = {}, {}, []
    for x in blocks:
        if x["variant"]=="control":
            continue
        assert np.array_equal(x["hands"],base["hands"]) and x["names"]==names
        key=(x["root"],x["variant"])
        vectors[key]=x["arms"]-base["arms"]
        repeats[key]=[]
        for r,e in x["cases"]:
            z=load_episode(x["path"],r)
            features_at_time=clock_features(z,meta[x["root"]][0],t,obj,rec,side,ac,lift,kind)
            keep=features_at_time["valid"].mean()>.90
            if kind!="acquire":
                keep=bool(keep and e["longest_event_s"]>=.4 and r["end_mechanism"]
                          and r["end_error_m"]<.40 and r["complete_episode"])
            if keep:
                repeats[key].append(features_at_time)
        details.append(dict(job=x["root"],key=x["variant"],used=len(repeats[key]),total=len(x["cases"])))
    center=[y for j in order for y in repeats[(j,"incumbent")]]
    # A collapse of a previously successful controller is a failure to
    # reproduce, not evidence of a useful local response.
    if not center:
        raise ValueError(f"{clip}: cannot reproduce contact on the two center conditions")
    lo=[m.m.joint(n).id for n in names[:29]]
    minj,maxj=m.m.jnt_range[lo].T
    enabled=np.array([any(n.startswith(s+"_") and any(j in n for j in ("wrist","elbow","shoulder"))
                    for s in ("left","right")) or n.startswith("waist_") for n in names[:29]])
    cap=np.array([.199 if n.startswith("waist_") else .399 for n in names[:29]])
    low=np.maximum(-cap,minj-q[:,7:36])
    high=np.minimum(cap,maxj-q[:,7:36])
    def bound(update):
        cmd=base["arms"].copy()
        trial=cmd+update
        cmd[:,enabled]=np.clip(trial,low,high)[:,enabled]
        cmd[:4]=0.
        return cmd
    output=dict(control=(np.zeros_like(base["arms"]),np.zeros_like(base["hands"])),
                incumbent=(base["arms"],base["hands"]))
    logs=dict(clip=clip,source=base["root"],source_variant=base["variant"],stage=kind,
            timing=timing,active_hands=side,selection=details,parameters={})

    def adjust(label,reg=.32,gain=1.,hand=None,drift=None,mode="mean"):
        if drift is None:
            drift=3.7 if kind=="settle" else 1.
        if hand is None:
            hand=1. if kind=="acquire" else .19
        def stats(records):
            z=np.stack([features(v,kind,hand,drift) for v in records])
            return np.median(z,axis=0),np.linalg.norm(np.std(z,axis=0))
        target,spread=stats(center)
        G,Y,cost,allowed=[],[],[],[]
        for key in keys:
            pos,neg=[repeats[j,key] for j in order]
            if not pos and not neg:
                continue
            p,ps=stats(pos) if pos else (target,0.)
            n,ns=stats(neg) if neg else (target,0.)
            divisor=int(bool(pos))+int(bool(neg))
            diff=(p-n)/divisor
            delta=sum((1-2*j)*vectors[g,key] for j,g in enumerate(order) if repeats[g,key])/divisor
            if np.max(abs(delta))<.001 or np.linalg.norm(diff)<1.e-7:
                continue
            noise=spread+.5*(ps+ns)
            if divisor==2:
                noise+=np.linalg.norm(.5*(p+n)-target)
            else:
                noise+=.75*np.linalg.norm(diff)
            G.append(diff)
            Y.append(delta)
            cost.append(noise)
            allowed.append(key)
        if not G:
            raise ValueError(f"{clip}: no valid perturbation pairs")
        G=np.array(G).T
        Y=np.array(Y)
        scale=max(.002,np.median(np.linalg.norm(G,axis=0)))
        diag=(reg*scale)**2+(.32*np.array(cost))**2
        x=np.linalg.solve(G.T@G+np.diag(diag),-G.T@target)
        if mode=="direction":
            # Use one-sided evidence when actuator saturation or contact
            # makes the measured response strongly asymmetric.
            for j,(key,direction) in enumerate(zip(allowed,np.sign(x))):
                side_key=order[0] if direction>0 else order[1]
                if not repeats[side_key,key]:
                    continue
                sample,ss=stats(repeats[side_key,key])
                G[:,j]=direction*(sample-target)
                Y[j]=direction*vectors[side_key,key]
            x=np.linalg.solve(G.T@G+np.diag(diag),-G.T@target)
        x*=gain
        x/=max(1.,np.linalg.norm(x,1)/(4.3 if kind!="settle" else 3.1),abs(x).max()/2.25)
        update=np.tensordot(x,Y,axes=(0,0))
        update/=max(1.,np.abs(update).max()/(.36 if kind!="settle" else .215))
        cmd=bound(update)
        output[label]=(cmd,base["hands"])
        logs["parameters"][label]=dict(coefficients=dict(zip(allowed,x.tolist())),
            raw_error_norm=float(np.linalg.norm(target)),change_rad=float(abs(cmd-base["arms"]).max()),
            linear_residual_norm_before_clipping=float(np.linalg.norm(G@x+target)),ridge=reg,
            estimate=mode,hand=hand,drift=drift,replicate_spread=float(spread))
    adjust("nominal")
    adjust("small",gain=.47)
    adjust("bold",gain=1.63)
    adjust("ridge",reg=.91)
    adjust("weak",reg=.068)
    adjust("firm",reg=.125,gain=1.54)
    adjust("relative",hand=.025,drift=.5)
    adjust("patch",hand=1.56,drift=1.5)
    adjust("quiet",hand=.05,drift=9.)
    adjust("quiet_high",hand=.08,drift=8.,gain=1.65)
    adjust("direction",mode="direction")
    adjust("direction_high",gain=1.59,mode="direction")
    adjust("direction_soft",gain=.57,mode="direction")
    adjust("direction_rigid",reg=.15,hand=.035,mode="direction")
    for cmd,motor in output.values():
        assert np.isfinite(cmd).all() and np.abs(cmd).max()<=.400001 and not cmd[:4].any()
        assert not motor[:31].any()
    return output,names,logs


def run(assets, records, history, output, seed):
    order=[p.name for p,e in history]
    assert len(order)==len(set(order))==2
    meta={p.name:lookup(p) for p,e in history}
    def propose(refs,c,rec,manifest,blocks,limits):
        return solve(refs,c,rec,manifest,blocks,order,meta)
    run_proposals(assets,records,history,output,seed,propose,__doc__,early_ramp=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","records","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    p.add_argument("--seed",type=int,required=True)
    run(**vars(p.parse_args()))
