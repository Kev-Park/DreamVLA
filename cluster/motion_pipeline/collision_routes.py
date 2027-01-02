"""Matched command removals and executed-pose SSIK routes.

Select a combination using earlier trials, then freeze the choice and try
the same settings in fresh slots. Use the measured posture at collisions,
including an object held by the required hands. Compare ordinary local IK
with SSIK candidates under identical wrist targets and angle bounds.
No manipulation of policy state, observed errors or contacts at test time.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
import ssik

from .carry_refinement import rank, smooth, fade
from .contact_score import hand_body, load_episode
from .coupled_patch import run_proposals
from .grip_clock import measured_grip
from .reference_diagnostics import RegisteredModel
from .ssik_arms import chain, local_pose, numerical


def movable(name, side):
    return name.startswith(side+"_") and any(s in name for s in ("hand","shoulder","wrist","elbow"))


def obstacles(m,c,side,held):
    """Return corrections for the affected hand or its attached load estimate."""
    hits=[]
    for h in m.d.contact:
        if h.dist>=-.0005:
            continue
        a,b=map(int,h.geom)
        if not (m.enabled(a) and m.enabled(b)):
            continue
        keys=[m.kinds[v] for v in (a,b)]
        bodies=[m.m.body(m.m.geom_bodyid[v]).name for v in (a,b)]
        if "robot" not in keys:
            continue
        if "object" in keys and any(hand_body(v,c) for v in bodies):
            continue
        # Slide the hand side away from the other member of the pair.
        part=[movable(v,side) for v in bodies]
        obj=held and side in c["active_hands"] and "object" in keys
        if obj:
            index=keys.index("object")
        elif sum(part)==1:
            index=part.index(True)
        else:
            continue
        normal=m.R@h.frame[:3]*(1. if index else -1.)
        elbow=any(k in bodies[index] for k in ("shoulder","elbow"))
        hits.append(dict(depth=float(-h.dist),direction=normal.tolist(),pair=bodies,
                         object=bool(obj),elbow=elbow))
    return sorted(hits,key=lambda h:-h["depth"])


def options(m,c,names,q,ob,side,held,h,arm,cols,limits,prior,current):
    """Check FK, command limits and independent robot geometry for both solvers."""
    m.pose(q,ob,names)
    target=local_pose(m,side)
    x=q[cols].copy()
    assert np.max(abs(arm.fk(x)-target))<1.e-5
    trunk=m.m.body("torso_link").id
    axis=m.R@m.d.xmat[trunk].reshape(3,3)
    distance=min(.115,h["depth"]+.018)
    # Use shoulder redundancy before moving the wrist for an elbow hit.
    shift=np.array(h["direction"])*(0. if h["elbow"] else distance)
    target[:3,3]+=axis.T@shift
    # A local displacement at the interfering link is useful as a guide
    # when holding the wrist still. The candidate must still satisfy FK.
    seed=x.copy()
    seed[1]+=(.33 if side=="left" else -.33)
    init=[numerical(arm,limits,target,y) for y in (x,seed)]
    exact=[s.q for s in arm.solve(target,q_seed=np.clip(x,*limits.T),respect_limits=True)]
    def score(y):
        if not np.isfinite(y).all() or (y<limits[:,0]-1e-5).any() or (y>limits[:,1]+1e-5).any():
            return None
        change=y-x
        # A saturated command cannot enforce this elbow or wrist exactly.
        # The final experiment separately tests a clipped, higher gain.
        if abs(change).max()>.46 or abs(current+change).max()>.49:
            return None
        cmd=prior+current+change
        if np.any(cmd<limits[:,0]-.06) or np.any(cmd>limits[:,1]+.06):
            return None
        row=q.copy()
        row[cols]=y
        obj=ob.copy()
        if held and side in c["active_hands"]:
            obj[:3]+=shift
        m.pose(row,obj,names)
        actual=local_pose(m,side)
        p=np.linalg.norm(actual[:3,3]-target[:3,3])
        a=Rotation.from_matrix(actual[:3,:3]@target[:3,:3].T).magnitude()
        if p>1.e-4 or a>.001:
            return None
        remain=obstacles(m,c,side,held)
        depth=max((v["depth"] for v in remain),default=0.)
        sat=np.linalg.norm(np.maximum(0.,abs(current+change)-.398))
        cost=np.linalg.norm(change)+sat*7+depth*145.
        return float(cost),change,float(depth)
    local=[a for a in map(score,init) if a is not None]
    extra=[a for a in map(score,exact) if a is not None]
    keep=(145.*h["depth"],np.zeros(7),h["depth"])
    base=min([keep]+local,key=lambda s:s[0])
    better=min([keep]+local+extra,key=lambda s:s[0])
    return base[1],better[1],dict(num_options=len(local),ssik_options=len(extra),
           ssik_returned=len(exact),chosen_ssik=bool(better[0]<base[0]-1.e-9),
           predicted_depth_local_m=base[2],predicted_depth_combined_m=better[2],
           prescribed_wrist_displacement_m=shift.tolist(),contact=h)


def routes(m,c,names,q,obj,t,b):
    local,extra=np.zeros_like(b["arms"]),np.zeros_like(b["arms"])
    records=[]
    draws=[]
    for r,e in b["cases"]:
        z=load_episode(b["path"],r)
        order=[z["joint_names"].tolist().index(n)+7 for n in names]
        inds=np.argmin(np.abs(z["time"][:,None]-t[None,:]),axis=0)
        w=np.linalg.norm(z["object_hand_force"][inds],axis=2)
        held=np.ones(len(t),bool)
        for side in c["active_hands"]:
            j=7*int(side=="right")
            held&=w[:,j:j+7].sum(1)>.1
        status=np.c_[z["qpos"][inds,:7],z["qpos"][inds][:,order]].astype(float)
        states=z["object_pose_wxyz"][inds].astype(float)
        draws.append((status,states,held,z["time"][-1],r["slot"]))
    for s in ("left","right"):
        arm,cols,limits=chain(m,s,names)
        # One strong constraint per neighboring time region. Keep both
        # repeats and choose the deeper observed violation in each region.
        peaks={}
        for status,states,held,end,slot in draws:
            for i in np.flatnonzero((t>.13)&(t<=end+.001)):
                m.pose(status[i],states[i],names)
                hits=obstacles(m,c,s,bool(held[i]))
                if not hits:
                    continue
                h=hits[0]
                k=int(t[i]/.34)
                if k not in peaks or peaks[k][0]["depth"]<h["depth"]:
                    peaks[k]=(h,i,status[i],states[i],bool(held[i]),slot)
        points=[{0:np.zeros(7)} for _ in range(2)]
        for h,k,row,o,held,slot in sorted(peaks.values(),key=lambda v:v[1]):
            va,vb,info=options(m,c,names,row,o,s,held,h,arm,cols,limits,q[k,cols],b["arms"][k,cols-7])
            info.update(time_s=float(t[k]),side=s,slot=slot,held=held,solver=str(arm.solver_name))
            records.append(info)
            for v,anchors in zip((va,vb),points):
                anchors[k]=v
        for value,anchors in zip((local,extra),points):
            prior=sorted(anchors)
            for k in prior[1:]:
                for i in (k-12,k+12):
                    if 0<i<len(t) and min(abs(j-i) for j in prior)>6:
                        anchors[i]=np.zeros(7)
            if len(anchors)>1:
                idx=sorted(anchors)
                d=PchipInterpolator(t[idx],np.array([anchors[i] for i in idx]),axis=0)(t.clip(0,t[idx[-1]]))
                value[:,cols-7]=smooth(d,2.7)*fade((t-.1)/.28)[:,None]
    return local,extra,records


def plan(refs,c,records,manifest,blocks,limits):
    m=RegisteredModel(refs,c)
    t,q,obj,names=m.load()
    timing=measured_grip(records,manifest,c,t,obj)
    valid=[p for p in blocks if not p["arms"][:31].any() and p["arms"].any() and p["hands"].any()]
    assert valid
    ref,=[p for p in valid if p["root"]=="drive03" and p["variant"]=="carry_large"]
    def grade(b):
        return rank(b)+sum(130*int(not r["native_pass"]) for r,_ in b["cases"])
    b=min(valid,key=grade)
    assert b["names"]==ref["names"]==names
    arm=b["arms"]
    hands=b["hands"]
    nominal=np.zeros_like(arm)
    free=np.zeros_like(hands)
    da,db,trials=routes(m,c,names,q,obj,t,b)
    cols=np.array([k for k,s in enumerate(names[:29]) if any(movable(s,side) for side in ("left","right"))])
    assert len(cols)==14
    joints=[m.m.joint(names[i]).id for i in cols]
    lo,hi=m.m.jnt_range[joints].T
    def offset(correction,gain):
        out=arm.copy()
        y=out[:,cols]+gain*correction[:,cols]
        out[:,cols]=np.clip(y,np.maximum(-.398,lo-q[:,cols+7]),np.minimum(.398,hi-q[:,cols+7]))
        out[:4]=0.
        return out
    choices=dict(control=(nominal,free),digits=(nominal,hands),body=(arm,free),paired=(arm,hands),
          numerical=(offset(da,1.),hands),ssik=(offset(db,1.),hands),
          stronger=(offset(db,1.72),hands),uniform=(ref["arms"],ref["hands"]))
    assert all(np.max(abs(x))<=.4 and not x[:4].any() and not y[:31].any() for x,y in choices.values())
    info=dict(clip=c["clip"],source=b["root"],source_variant=b["variant"],timing=timing,
              active_hands=c["active_hands"],closure_s=float(t[timing["closure_frame"]]),
              ssik_version=ssik.__version__,solver_calls=len(trials),
              ssik_changes=sum(v["chosen_ssik"] for v in trials),
              ssik_max_command_difference_rad=float(abs(choices["numerical"][0]-choices["ssik"][0]).max()),
              constraints=trials,selection_score=grade(b),source_sha256=[r["data_sha256"] for r,_ in b["cases"]])
    return choices,names,info


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("assets","records","output"):
        p.add_argument(f,type=Path)
    p.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run_proposals(a.assets,a.records,a.history,a.output,a.seed,plan,__doc__,pairs=2,early_ramp=True)
