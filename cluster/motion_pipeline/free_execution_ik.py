"""Correct the first unresolved spatial error in a frozen command.

When a hand actually grazes the room, fit an alternate path at the closest
phalange, not at the wrist. During a supported grip, estimate translations
of the load from free rollouts. Use a shared correction for both hands and
a small differential correction for missed opposition. Every fit is offline.
The robot, all digits and payload stay dynamic throughout the subsequent test.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .carry_refinement import clamp_vec, fade, smooth
from .contact_score import hand_body, load_episode
from .coupled_patch import box_step, fit_cubic, run_proposals
from .execution_probes import core
from .freeze_commands import content
from .grip_clock import measured_grip
from .reference_diagnostics import RegisteredModel, digest


def corrections(m,c,t,q,obj,names,b,timing,record,clock):
    sides=c["active_hands"]
    arm=np.array([k for k,n in enumerate(names[:29])
                  if any(s in n for s in ("elbow","shoulder","wrist"))])
    ids=np.array([m.m.joint(names[i]).id for i in arm])
    dofs=m.m.jnt_dofadr[ids]
    log=core(m,c,t,names,b,ids)
    grasp=t[timing["closure_frame"]]
    lift=t[timing["first_lift_frame"]]
    n=len(t)
    h=len(arm)
    def fit(B,d,damping=.057):
        return fit_cubic(t,box_step(B.reshape(n,-1,h),d.reshape(n,-1),
            np.full((n,h),-.37),np.full((n,h),.37),np.full(h,damping)))

    def transfer(v,lead):
        # The motor trajectory keeps its own clock. Map the encoder correction
        # through the inverse of the previous command lookup, including holds.
        x=np.column_stack([np.interp(t+lead,t,a) for a in v.T])
        if clock is not None:
            u,i=np.unique(clock,return_index=True)
            x[i[-1]]=np.median(x[i[-1]:],axis=0)
            x=np.column_stack([np.interp(t,u,a[i]) for a in x.T])
        x[:4]=0.
        return x*fade((t-.10)/.18)[:,None]

    # Each overlap casts a short, smooth correction around the measured event.
    # Preserve its world normal until we check alternative lift/retreat arcs.
    Jtip=np.zeros((n,3,h))
    displacement=np.zeros((n,3))
    hits={}
    for k,(a,o) in enumerate(zip(log["q"],log["o"])):
        if t[k]>=grasp-.32:
            break
        m.pose(a,o,names)
        best=None
        for hit in m.d.contact:
            g,j=map(int,hit.geom)
            sign=1.
            if m.kinds[j]=="room":
                g,j=j,g
                sign=-1.
            if m.kinds[g]!="room" or m.kinds[j]!="robot" or hit.dist>=0:
                continue
            part=m.m.body(m.m.geom_bodyid[j]).name
            if not hand_body(part,c) or not m.enabled(g) or not m.enabled(j):
                continue
            if best is None or best[0]>hit.dist:
                best=(float(hit.dist),int(m.m.geom_bodyid[j]),hit.pos.copy(),sign*hit.frame[:3],g)
        if best:
            gap,body,point,normal,room=best
            jac=np.zeros((3,m.m.nv))
            mj.mj_jac(m.m,m.d,jac,None,point,body)
            Jtip[k]=m.R@jac[:,dofs]
            displacement[k]=(m.R@normal)*(.05-gap)
            key=m.m.body(body).name+" / "+m.m.geom(room).name
            hits.setdefault(key,[]).append(k)
    pulse=np.linalg.norm(displacement,axis=1)>.0
    paths={}
    if pulse.any():
        actual=np.flatnonzero(pulse)
        nearest=actual[np.argmin(abs(t[:,None]-t[actual]),axis=1)]
        envelope=fade((.47-abs(t-t[nearest]))/.32)*fade((grasp-.31-t)/.40)
        pose=Jtip[nearest]
        z=np.array([0.,0.,1.])
        normals=displacement[nearest]
        for key,goal in [("surface",normals),("up",.086*z+normals*.25),
                         ("long",normals*.69+.058*z)]:
            paths[key]=fit(pose,smooth(goal*envelope[:,None],2.6))

    # Residuals when every hand really bears load. Detached free-fall is
    # not a desired wrist displacement. Use all repeats with actual contact.
    samples=[]
    for r,e in b["cases"]:
        z=load_episode(b["path"],r)
        idx=np.argmin(abs(t[:,None]-z["time"]),axis=1)
        force=np.linalg.norm(z["object_hand_force"][idx],axis=-1)
        engaged=(t<=z["time"][-1]+.005)&record["carry"].astype(bool)
        for side in sides:
            j=7*int(side=="right")
            engaged &= force[:,j:j+7].sum(1)>.1
        diff=obj[:,:3]-z["object_pose_wxyz"][idx,:3]
        engaged &= np.linalg.norm(diff,axis=1)<.23
        samples.append((engaged,diff))
    ok,error=map(np.stack,zip(*samples))
    ok=ok.astype(float)
    num=smooth((error*ok[:,:,None]).sum(0),3.3)
    coverage=smooth(ok.mean(0),3.3)
    d=num/np.maximum(.25,len(samples)*coverage[:,None])
    d=clamp_vec(d,.112)*np.minimum(1.,1.6*coverage)[:,None]
    # Small changes at grasp onset can delete an otherwise stable contact.
    d*=fade((t-lift+.14)/.42)[:,None]
    low=fade((t-lift-.30)/.93)
    P=log["P"].copy()
    P[:,:,3:]*=.114
    def transport(res):
        return fit(P,np.concatenate([res,np.zeros_like(res)],axis=2))
    residual=np.repeat(d[:,None,:],len(sides),axis=1)
    paths["carry"]=transport(residual)
    paths["middle"]=transport(residual*fade((t[-1]-t-.64)/.61)[:,None,None])
    paths["level"]=transport(residual*np.array([.13,.13,1.]))
    if len(sides)==2:
        target=record["wrist_xyz"][:,0]-record["wrist_xyz"][:,1]
        axis=Rotation.from_quat(obj[:,[4,5,6,3]]).apply(target)
        axis/=np.maximum(.05,np.linalg.norm(axis,axis=1))[:,None]
        inward=axis[:,None,:]*np.array([-1.,1.])[None,:,None]
        end=t[np.flatnonzero(record["carry"])[-1]]
        paths["span"]=transport(.029*inward*(low*fade((end+.19-t)/.53))[:,None,None])
        paths["raise_load"]=transport(np.tile([0.,0.,.052],(n,2,1))*(low*fade((end-.13-t)/.76))[:,None,None])
    diag=dict(episodes=[r["data_sha256"] for r,_ in b["cases"]],
              measured_sha256=log["rep_sha"],free_side_hits=hits,valid_steps=int(np.sum(coverage>.5)),
              largest_mm=float(np.linalg.norm(d,axis=1).max()*1000),
              amplitude_rad={k:float(abs(x).max())for k,x in paths.items()})
    return arm,paths,transfer,diag

def options(paths):
    if "surface" in paths:
        for label in ["surface","up","long"]:
            for alpha,lead in [(.55,.12),(1.,.12),(1.55,.12),(.92,.24)]:
                yield {label:alpha},lead
        yield {"surface":1.72,"up":.50},.16
    elif "span" in paths:
        for scale,tight,raise_up in [(.35,0.,0.),(.77,0.,0.),(1.25,0.,0.),
           (0.,.65,0.),(0.,1.35,0.),(0.,-.52,0.),(.74,.67,0.),(.68,1.42,0.),
           (.75,-.55,0.),(.38,.84,.55),(.28,1.3,1.1),(.60,0.,1.15),(.20,-.32,.69)]:
            yield dict(carry=scale,span=tight,raise_load=raise_up),.14
    else:
        for label in ["carry","middle","level"]:
            for alpha,lead in [(.46,.12),(.87,.12),(1.49,.12),(1.03,.25)]:
                yield {label:alpha},lead
        yield {"middle":.85,"carry":.34},.18


def trial(frozen,refs,c,records,manifest,blocks,limits):
    source=json.loads(frozen.read_text())
    assert source["complete"] and source["manifest_sha256"]==manifest
    spec,=[s for s in source["clips"] if s["clip"]==c["clip"]]
    m=RegisteredModel(refs,c)
    t,q,obj,names=m.load()
    timing=measured_grip(records,manifest,c,t,obj)
    assert timing==spec["timing"]
    with np.load(records/(c["clip"]+".npz")) as z:
        contact=dict(z)
    def find(label):
        sel=spec["selection"][label]
        b,=[b for b in blocks if b["root"]==sel["job"] and b["variant"]==sel["option"]]
        assert b["names"]==names
        assert content(b["arms"],b["hands"],spec["settle_time_s"].get(label))==sel["command_sha256"]
        return b
    prior="clearance"
    base=find(prior)
    clock=spec["settle_time_s"].get(prior)
    arm,basis,project,diag=corrections(m,c,t,q,obj,names,base,timing,contact,clock)
    a=base["arms"]
    options_out={}
    lower,upper=m.m.jnt_range[[m.m.joint(names[i]).id for i in arm]].T
    lo=np.maximum(-.399,lower-q[:,arm+7])
    hi=np.minimum(.399,upper-q[:,arm+7])
    info=dict(clip=c["clip"],stage=spec["stage"],source=base["root"],source_variant=base["variant"],
          active_hands=c["active_hands"],parameters={},support_ik={},settle_time_s={},timing=timing,
          selection_sha256=digest(frozen),measurements=diag)
    def save(k,src,delta,params):
        b=find(src)
        options_out[k]=(delta,b["hands"])
        info["parameters"][k]=params
        info["support_ik"][k]=spec["support_ik"][src]
        if src in spec["settle_time_s"]:
            info["settle_time_s"][k]=spec["settle_time_s"][src]
        assert np.isfinite(delta).all() and not delta[:4].any() and abs(delta).max()<=.4
    for src in ("control","progress","clearance"):
        save(src,src,find(src)["arms"],None)
    for i,(w,delay) in enumerate(options(basis)):
        change=project(sum(value*basis[key] for key,value in w.items()),delay)
        delta=a.copy()
        delta[:,arm]=np.clip(a[:,arm]+change,lo,hi)
        delta[:4]=0.
        save("next%02d"%i,prior,delta,dict(coefficients=w,anticipation=delay))
    assert len(options_out)==16
    return options_out,names,info


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","records","output"):
        parser.add_argument(k,type=Path)
    parser.add_argument("--frozen",type=Path,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--history",action="append",type=Path,nargs=2,required=True)
    args=parser.parse_args()
    def propose(*items):
        return trial(args.frozen,*items)
    run_proposals(args.assets,args.records,args.history,args.output,args.seed,propose,__doc__,early_ramp=True)
