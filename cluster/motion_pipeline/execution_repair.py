"""Refine the first unresolved failure in measured, unrestrained execution.

Select a parent over all of its repeats. Distinguish a lost contact patch, a
blocked route, and a loaded path that misses the terminal condition. Produce
paired controls and low-dimensional corrections. Do not edit the body reset,
policy, observations schema, support geometry, desired motion or scoring clock.
"""
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .carry_refinement import fade, clamp_vec
from .coupled_patch import run_proposals, features, fit_cubic, box_step
from .contact_score import load_episode
from .execution_probes import core
from .execution_refinement import hold_clock
from .free_execution_ik import corrections
from .grip_clock import measured_grip
from .reference_diagnostics import digest, RegisteredModel


def select(blocks,audit):
    # A contact failure takes precedence over transport error. A planned
    # pickup cannot be certified solely by the arm taking a wide detour.
    results={}
    for b in blocks:
        rows=[]
        for r,e in b["cases"]:
            v=audit[r["data_sha256"]]
            assert v["job"]==b["root"] and v["variant"]==b["variant"] and v["slot"]==r["slot"]
            g=v["geometry"]
            room=v["room_approach"]
            rows.append([r["complete_episode"],e["full_event"],r["carry_contact"],
                         r["carry_near"],r["carry_joint"],e["longest_event_s"],
                         v["transport_before_stability"],r["task_pass"],r["all_pass"] and e["full_event"],
                         g["passed"],g["max_depth_mm"][0],room["min_mm"],
                         v["video"]["wrist"]["raw_px"],e["all_required_patches_during_carry_s"]])
        assert len(rows)>=2
        results[b["variant"]]=np.array(rows,float)
    def classify(x):
        contact,geometry=np.median(x[:,[2,10]],0)
        if contact<.52:
            return "patch"
        if geometry>12.:
            return "route"
        return "path"
    stage=classify(results["clearance"])
    def score(matrix):
        ok,lift,touch,near,joint,duration,travel,stable,full,clear,depth,room,view,patch=matrix.T
        quality=ok+lift+.26*joint+.4*near-.004*view
        if stage=="patch":
            quality+=np.minimum(2.5,duration)+.45*np.minimum(2.,patch)+touch-.007*depth
        elif stage=="route":
            quality+=.83*touch+.75*joint+.08*duration-.028*depth
        else:
            quality+=clear+.55*travel+.4*stable+.4*full+np.clip(room/30.,-1.,1.)-.025*depth
        return float(quality.mean()-.3*quality.std())
    scores={k:score(x) for k,x in results.items() if k!="control"}
    return stage,max(scores,key=scores.get),scores


def shift(t,x,lead):
    return np.column_stack([np.interp(t+lead,t,v) for v in x.T])


def recontact(m,c,t,q,obj,names,record,b,cols,onset,lift,finish,physical):
    """Place the intended load-bearing fingertips at approach, before slip.

    Measure the bias while the object still has environmental support.
    Estimate the relative arrangement of the hands separately from common
    translation. After release of the support, never follow a falling object.
    """
    n=len(t)
    sides=c["active_hands"]
    ids=[m.m.joint(names[k]).id for k in cols]
    err,J,_,valid=features(m,c,t,names,q,obj,record,b,cols,m.m.jnt_dofadr[ids])
    which=np.array([[record["body_names"].tolist().index(s+"_hand_"+k+"_link")
                     for k in ("thumb_2","index_1","middle_1")] for s in sides])
    start=(t>=onset-.05)&(t<=lift+.38)
    hot=record["contact_mask"][start][:,which].mean(0)
    assert hot.shape==(len(sides),3)
    motor=[]
    for r,e in b["cases"]:
        z=load_episode(b["path"],r)
        order=[7+z["joint_names"].tolist().index(k) for k in names[29:]]
        ix=np.argmin(abs(t[:,None]-z["time"]),axis=1)
        motor.append(physical-z["qpos"][ix][:,order])
    bend=fit_cubic(t,np.median(motor,axis=0))
    bend*=fade((t-onset+.24)/.34)[:,None]*fade((finish+.13-t)/.44)[:,None]
    bend[:31]=0.
    # Link positions are actual distal link origins, not assumed contacts.
    # Include three wrist axes to distinguish locally similar contacts.
    weights=np.broadcast_to([.94,.65,.65,.65,.55,.55,.55,.15],(len(sides),8)).copy()
    weights[:,4:7]+=1.55*hot
    jac=(J*weights[None,:,:,None,None]).reshape(n,-1,len(cols))
    low,hi=np.full((n,len(cols)),-.32),np.full((n,len(cols)),.32)
    raw=np.mean(err[(t>onset-.12)&(t<=lift+.05)],axis=0)
    rel=err-err.mean(axis=1,keepdims=True) if len(sides)>1 else err
    close=clamp_vec(.67*err+.33*rel,.102)
    # As the hands rise, retain a decaying component of the bias just
    # before closure. This isolates the late drift from the acquisition.
    held=fade((t-lift+.10)/.67)
    fixed=clamp_vec(raw,.093)
    def solve(goal):
        rhs=(goal*weights[None,:,:,None]).reshape(n,-1)
        return fit_cubic(t,box_step(jac,rhs,low,hi,np.full(len(cols),.111))*valid[:,None])
    A=solve(close)
    B=solve(np.broadcast_to(fixed,err.shape))
    finish_gate=fade((finish+.19-t)/.61)
    first=[e["first_any_contact_s"] for _,e in b["cases"] if e["first_any_contact_s"] is not None]
    # A thumb can strike the object long before either digit patch loads.
    begin=max(.29,min(onset-.94,float(np.median(first))-.52 if first else onset-.94))
    enter=fade((t-begin+.40)/.63)*finish_gate
    diag=dict(expected_pad_fraction=hot.tolist(),early_error_mm=(1000*raw[:,4:7]).tolist(),
              early_contact_s=first,begins_s=begin)
    def propose(gain,prior,carry,angle,lead=.12):
        mix=held[:,None]*prior
        dq=((1.-mix)*A+mix*B)*(enter*(1.+(carry-1.)*held))[:,None]
        dq=gain*shift(t,dq,lead)*fade((t-.105)/.29)[:,None]
        dh=np.clip(shift(t,bend,.08)*angle,-.24,.24)
        dh[:31]=0.
        return dq,dh
    choices=[(.33,1.,.48,0.),(.65,1.,.56,0.),(1.,1.,.55,0.),
             (.40,0.,.84,0.),(.75,0.,.75,0.),(1.17,0.,.65,0.),
             (.0,0.,.0,.63),(.43,.6,.60,.52),(.78,.52,.68,.64),
             (.77,.8,.53,-.38),(.52,.63,1.,.50,.22),(.63,.45,.93,.52,.019),
             (1.15,.56,.74,.53,.18)]
    return [(dict(patch=list(x)),*propose(*x),None) for x in choices],diag

def bypass(m,c,t,names,b,cols,onset,lift,clock):
    """Route the whole active forearm around a thigh, beyond its silhouette.

    The shortest contact normal can point across the leg when the wrist is
    already deep inside. Probe routes in front of and lateral to the thigh
    in the actual horizontal pelvis frame. Start before the first crossing.
    """
    ids=np.array([m.m.joint(names[k]).id for k in cols])
    obs=core(m,c,t,names,b,ids)
    sides=c["active_hands"]
    idx=[int(s=="right") for s in sides]
    rotation=Rotation.from_quat(obs["q"][:,[4,5,6,3]]).as_matrix()
    forward=rotation[:,:,0].copy()
    forward[:,2]=0.
    forward/=np.maximum(.01,np.linalg.norm(forward,axis=1,keepdims=True))
    lateral=np.cross([0.,0.,1.],forward)
    outward=lateral[:,None,:]*(1.-2.*np.array(idx))[None,:,None]
    J=obs["J"].copy()
    J[:,:,3:]*=.107
    E=obs["elbows"][:,idx]
    hits=[]
    for key,h in obs["conflicts"].items():
        if h["deepest_mm"]>3 and any(k in key for k in ("hip","knee","ankle")) and any(
                k in key for k in ("elbow","wrist","hand","object")):
            hits.append(h)
    start=min([onset-.6]+[v["first_s"] for v in hits if v["last_s"]>onset-1.83])
    end=max([lift+.8]+[v["last_s"] for v in hits if v["first_s"]<lift+2.])
    gate=fade((t-start+.58)/.5)*fade((end+.64-t)/.57)
    left=fade((onset+.18-t)/.56)
    right=fade((t-lift+.15)/.56)
    middle=1.-np.maximum(left,right)
    low=np.full((len(t),len(cols)),-.34)
    def propose(front,outside,reach,side,elbow,keep,advance=.15):
        curve=(gate*(left*front+right*reach))[:,None,None]
        spring=(gate*(left*outside+right*side))[:,None,None]
        u=forward[:,None,:]*curve+outward*spring
        u+=middle[:,None,None]*gate[:,None,None]*(reach*forward[:,None,:]+side*outward)*keep
        arm=u*.44+outward*(elbow*gate)[:,None,None]
        rhs=np.concatenate((u,np.zeros_like(u),.74*arm),axis=2)
        jac=np.concatenate((J,.74*E),axis=2)
        y=box_step(jac.reshape(len(t),-1,len(cols)),rhs.reshape(len(t),-1),
                   low,-low,np.full(len(cols),.088))
        dq=shift(t,fit_cubic(t,y),advance)
        if clock is not None:
            a,k=np.unique(clock,return_index=True)
            dq=np.column_stack([np.interp(t,a,v[k]) for v in dq.T])
        return dq*fade((t-.105)/.28)[:,None]
    # Metre displacements of the wrist and elbow. Retain unmodified digits.
    choices=[(.11,.05,.079,.0,.053,.14),(.13,.01,.13,0.,.04,.33),
             (.14,-.04,.116,-.025,.08,.27),(.12,.06,.14,.03,.11,.28),
             (.065,.12,.082,.075,.11,.10),(.14,.14,.095,.065,.105,.27),
             (.075,-.08,.087,-.07,-.025,.31),(.128,-.08,.138,-.06,.06,.23),
             (.12,.05,.0,.0,.095,0.),(.0,.0,.13,0.,.12,.04),
             (.105,.08,.147,.035,.06,.58,.08),(.09,-.045,.129,.015,.12,.1,.23),
             (.0,.0,.0,.0,.145,0.)]
    diag=dict(source=obs["rep_sha"],support_conflicts=hits,affected_interval_s=[start,end])
    return [(dict(corridor=list(x)),propose(*x),np.zeros_like(b["hands"]),clock) for x in choices],diag

def path_fit(m,c,t,q,obj,names,b,timing,record,clock):
    """One additional error-feedback step on the actually loaded path."""
    cols,directions,project,info=corrections(m,c,t,q,obj,names,b,timing,record,clock)
    assert clock is not None
    lift=t[timing["first_lift_frame"]]
    anchor=t[-1]-clock[-1]
    quiet=t[-1]-t[np.flatnonzero(np.isclose(clock,clock[-1],atol=1.e-5,rtol=0))[0]]
    # Any retiming applies only to the encoder and after lift. Test a
    # different settle cue without moving the task horizon or relaxing it.
    def stop(extra,offset):
        if extra==0. and offset==0.:
            return clock
        qtime=np.clip(quiet+extra,.45,t[-1]-lift-.68)
        htime=np.clip(anchor+offset,.08,qtime-.005)
        return hold_clock(t,lift,qtime,htime).tolist()
    options=[]
    for mid,full,level,lead,extra,offset in (
        (.41,0.,0.,.10,0.,0.),(.89,0.,0.,.10,0.,0.),(1.36,0.,0.,.10,0.,0.),
        (.68,.22,0.,.17,0.,0.),(.75,0.,.52,.08,0.,0.),
        (.71,.26,0.,.04,0.,0.),(.11,.53,0.,.14,0.,0.),
        (0.,0.,0.,.1,.18,.04),(0.,0.,0.,.1,.24,-.06),
        (.75,.17,0.,.11,.18,.015),(.64,.25,.24,.14,.15,-.08),
        (.35,.41,0.,.13,.12,.095),(.13,.28,.30,.09,.22,-.07)):
        p=mid*directions["middle"]+full*directions["carry"]+level*directions["level"]
        inherited=stop(extra,offset)
        params=dict(middle=mid,carry=full,vertical=level,advance=lead,quiet_s=extra,anchor_s=offset)
        options.append((params,project(p,lead),np.zeros_like(b["hands"]),inherited))
    info.update(quiet_s=float(quiet),anchor_s=float(anchor))
    return cols,options,info


def plan(index,screen_path,refs,c,records,manifest,blocks,limits):
    stage,src,scores=select(blocks,index)
    variants={b["variant"]:b for b in blocks}
    assert len(variants)==len(blocks)
    b=variants[src]
    doc=json.loads((b["path"]/"report.json").read_text())
    command=Path(doc["study"]["command_bank"]["path"])
    assert digest(command)==doc["command_bank_sha256"]
    prior,=[k for k in json.loads(command.read_text())["clips"] if k["clip"]==c["clip"]]
    m=RegisteredModel(refs,c)
    t,q,obj,names=m.load()
    assert names==b["names"]
    timing=measured_grip(records,manifest,c,t,obj)
    assert timing==prior["timing"]
    clock=prior["settle_time_s"].get(src)
    onset=t[timing["closure_frame"]]
    lift=t[timing["first_lift_frame"]]
    with np.load(records/(c["clip"]+".npz"),allow_pickle=False) as a:
        rec=dict(a)
    with np.load(refs/c["reference"],allow_pickle=False) as a:
        motor=a["finger_joint_positions"].astype(float)
        physical=a["finger_physical_joint_positions"].astype(float)
        assert a["finger_joint_names"].tolist()==names[29:]==limits["names"]
    finish=t[np.flatnonzero(rec["carry"])[-1]]
    cols=np.array([j for j,k in enumerate(names[:29]) if any(k.startswith(s+"_") for s in c["active_hands"])
                   and any(a in k for a in ("shoulder","wrist","elbow"))])
    assert len(cols)==7*len(c["active_hands"])
    if stage=="patch":
        assert clock is None
        updates,evidence=recontact(m,c,t,q,obj,names,rec,b,cols,onset,lift,finish,physical)
    elif stage=="route":
        updates,evidence=bypass(m,c,t,names,b,cols,onset,lift,clock)
    else:
        cols,updates,evidence=path_fit(m,c,t,q,obj,names,b,timing,rec,clock)
    low,hi=m.m.jnt_range[[m.m.joint(names[j]).id for j in cols]].T
    lo=np.maximum(-.399,low-q[:,7+cols])
    high=np.minimum(.399,hi-q[:,7+cols])
    out={}
    meta=dict(clip=c["clip"],active_hands=c["active_hands"],source=b["root"],source_variant=src,
              timing=timing,stage=stage,parameters={},settle_time_s={},support_ik={},ranking=scores,
              screen_sha256=digest(screen_path),evidence=evidence,
              parent_cases=[r["data_sha256"] for r,_ in b["cases"]])
    def keep(key,variant,delta,hand,warp,params):
        assert not delta[:4].any() and not hand[:31].any()
        assert abs(delta).max()<=.4 and abs(hand).max()<=.401
        assert np.isfinite(delta).all() and np.isfinite(hand).all()
        if warp is not None:
            meta["settle_time_s"][key]=warp
        meta["support_ik"][key]=prior["support_ik"][variant]
        meta["parameters"][key]=params
        out[key]=(delta,hand)
    for key,v in [("control","control"),("clearance","clearance"),("parent",src)]:
        keep(key,v,variants[v]["arms"],variants[v]["hands"],prior["settle_time_s"].get(v),None)
    for i,(params,dq,dh,warp) in enumerate(updates):
        change=b["arms"].astype(float).copy()
        change[:,cols]=np.clip(change[:,cols]+dq,lo,high)
        change[:4]=0.
        assert np.min(change[:,cols]+q[:,7+cols]-low)>-.0011
        assert np.max(change[:,cols]+q[:,7+cols]-hi)<.0011
        hand=b["hands"]
        if dh.any():
            hand=np.clip(motor+np.clip(hand+dh,-.399,.399),limits["lower"],limits["upper"])-motor
            hand[:31]=0.
        keep("repair%02d"%i,src,change,hand,warp,params)
    assert len(out)==16
    return out,names,meta


def run(assets,records,output,seed,history,screen,trace):
    assert len(history)==1
    job=history[0][0]
    doc=json.loads(screen.read_text())
    proof=json.loads(trace.read_text())
    assert doc["dense_geometry"] and doc["complete"] and proof["complete"]
    assert doc["jobs"][job.name]["report"]==proof["report_sha256"]==digest(job/"results/report.json")
    assert doc["jobs"][job.name]["audit"]==digest(job/"audit/scores.json")
    assert doc["jobs"][job.name]["bank"]==proof["command_sha256"]
    index={x["sha256"]:x for x in doc["cases"] if x["job"]==job.name}
    def propose(*args):
        return plan(index,screen,*args)
    run_proposals(assets,records,history,output,seed,propose,__doc__,early_ramp=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","records","output"):
        p.add_argument(k,type=Path)
    for k in ("screen","trace"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--history",nargs=2,action="append",type=Path,required=True)
    run(**vars(p.parse_args()))
