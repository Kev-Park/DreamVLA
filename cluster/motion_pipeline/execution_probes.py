"""Paired system identification of the frozen tracker's response to task-space edits.

Identify the earliest repeatable failure from prior executions. Probe the
local wrist, payload or settling response on both sides of the *same*
command. No changes to the demonstration, policy, sensors, time limit or
control law. For each edit, consider the ten-frame encoder preview. Rigid
payload Jacobians only predict candidate motions. No attachment is used
in simulation. The same routine handles unilateral and bilateral reaches.
"""
import argparse
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.ndimage import maximum_filter1d
from scipy.spatial.transform import Rotation

from .carry_refinement import fade, smooth
from .coupled_patch import box_step, fit_cubic, run_proposals
from .contact_score import load_episode
from .grip_clock import measured_grip
from .reference_diagnostics import RegisteredModel
from .surface_refinement import projection


def reached(r):
    return bool(r["complete_episode"] and r["carry_unsupported"]>=.9 and
             r["carry_contact"]>=.8 and r["carry_near"]>=.8 and r["end_error_m"]<.05
             and r["end_mechanism"])


def stage(b):
    # Require agreement across half the repeats before protecting a stage.
    threshold=len(b["cases"])/2
    if sum(reached(r) and e["full_event"] for r,e in b["cases"])>=threshold:
        return "settle"
    if sum(e["full_event"] for r,e in b["cases"])>=threshold:
        return "transport"
    return "acquire"


def core(m,c,t,names,b,jid):
    """Compute response directions in measured configurations near the median execution."""
    sides=c["active_hands"]
    dofs=m.m.jnt_dofadr[jid]
    records=[]
    for r,e in b["cases"]:
        z=load_episode(b["path"],r)
        order=[z["joint_names"].tolist().index(n)+7 for n in names]
        k=np.argmin(abs(z["time"][:,None]-t),axis=0)
        q=np.c_[z["qpos"][k,:7],z["qpos"][k][:,order]].astype(float)
        o=z["object_pose_wxyz"][k].astype(float)
        keep=np.ones(len(t),bool)
        for side in sides:
            j=7*int(side=="right")
            keep &= np.linalg.norm(z["object_hand_force"][k,j:j+7],axis=2).sum(1)>.1
        records.append((q,o,keep,r,e))
    # A real replay preserves coherent contact frames. Choose by agreement
    # with the group rather than maximizing equality to the goal.
    Y=np.stack([np.c_[x[:,:3],x[:,7:36]*.14,u[:,:3]] for x,u,*_ in records])
    valid=[i for i,(_,_,_,r,e) in enumerate(records) if e["full_event"] and r["complete_episode"]]
    use=valid or list(range(len(Y)))
    dist=((Y-np.median(Y[use],axis=0))**2).sum(axis=(1,2))
    q,o,held,r,e=records[min(use,key=lambda k:dist[k])]
    J=np.zeros((len(t),len(sides),6,len(jid)))
    P=np.zeros_like(J)
    outward=np.zeros((len(t),2,3))
    elbows=np.zeros((len(t),2,3,len(jid)))
    wrists=np.zeros_like(elbows)
    avoid=np.zeros((len(t),len(jid)))
    conflicts={}
    for i,now in enumerate(t):
        m.pose(q[i],o[i],names)
        avoid[i]=projection(m,c,dofs,bool(held[i]),.025,conflicts,now)
        frame=m.R@m.d.xmat[m.root].reshape(3,3)
        for l,s in enumerate(("left","right")):
            bid=m.m.body(s+"_wrist_yaw_link").id
            eid=m.m.body(s+"_elbow_link").id
            jac,rot=np.zeros((2,3,m.m.nv))
            mj.mj_jacBody(m.m,m.d,jac,None,eid)
            elbows[i,l]=m.R@jac[:,dofs]
            outward[i,l]=frame[:,1]*(1-2*l)
            mj.mj_jacBody(m.m,m.d,jac,rot,bid)
            wrists[i,l]=m.R@jac[:,dofs]
            if s not in sides:
                continue
            j=sides.index(s)
            J[i,j]=np.vstack((wrists[i,l],m.R@rot[:,dofs]))
            mj.mj_jac(m.m,m.d,jac,rot,m.R.T@(o[i,:3]-m.t),bid)
            P[i,j]=np.vstack((m.R@jac[:,dofs],m.R@rot[:,dofs]))
    return dict(J=J,P=P,outward=outward,elbows=elbows,wrists=wrists,avoid=avoid,
             q=q,o=o,conflicts=conflicts,rep=r["slot"],rep_sha=r["data_sha256"])


def make(refs,c,records,manifest,b,mode):
    m=RegisteredModel(refs,c)
    t,q,obj,names=m.load()
    assert names==b["names"]
    sides=c["active_hands"]
    arm=b["arms"].astype(float)
    hands=b["hands"].astype(float)
    clock=measured_grip(records,manifest,c,t,obj)
    grasp=t[clock["closure_frame"]]
    lift=t[clock["first_lift_frame"]]
    focus=stage(b)
    cols=np.array([j for j,n in enumerate(names[:29]) if any(
        s in n for s in ("shoulder","elbow","wrist","waist_"))])
    waist=np.array([names[j].startswith("waist_") for j in cols])
    ids=np.array([m.m.joint(names[j]).id for j in cols])
    lim=np.where(waist,.199,.399)
    l,h=m.m.jnt_range[ids].T
    low=np.maximum(-lim,l-q[:,cols+7])
    high=np.minimum(lim,h-q[:,cols+7])
    cur=arm[:,cols]
    floor=np.minimum(low-cur,0.)
    ceil=np.maximum(high-cur,0.)
    assert (low<=high).all()
    measured=core(m,c,t,names,b,ids)
    info=dict(clip=c["clip"],source_variant=b["variant"],source=b["root"],stage=focus,
            timing=clock,measured_slot=measured["rep"],measured_sha256=measured["rep_sha"],
            conflicts=measured["conflicts"],closure_s=float(grasp),first_lift_s=float(lift),
            active_hands=sides,proposals={},mode=mode)
    opts=dict(control=(np.zeros_like(arm),np.zeros_like(hands)),incumbent=(arm,hands))
    def add(key,val,span,desc,lead=0.,newhands=None):
        # Correct the actual command at its own time index. Never shift the
        # target, the sensor stream or the task evaluation clock.
        if lead:
            val=np.column_stack([np.interp(t+lead,t,v) for v in val.T])
        out=arm.copy()
        weight=span*fade((t-.10)/.27)
        changed=fit_cubic(t,val)*weight[:,None]
        out[:,cols]=np.clip(cur+changed,low,high)
        out[:4]=0.
        opts[key]=(out,hands if newhands is None else newhands)
        info["proposals"][key]=dict(edit=desc,peak_rad=float(np.abs(out-arm).max()),
              saturated=int(np.count_nonzero(np.abs(out[:,cols]-cur-changed)>.00005)))
    def least(coeff,rhs,width=.055,move_waist=False):
        A=coeff.reshape(len(t),-1,len(cols))
        cost=width*np.where(waist,2.3 if move_waist else 1000.,1.)
        raw=box_step(A,rhs.reshape(len(t),-1),floor,ceil,cost)
        if not move_waist:
            raw[:,waist]=0.
        return raw

    if mode=="clearance":
        # Widen the free arm's path in the pelvis frame. Reduce the elbow
        # term near grasp and minimize induced grasp displacement. When the
        # limb folds against a leg, shortest-path separation can put it on
        # the wrong side. Compare the surface normal to this exterior path.
        near=fade((t-grasp+1.20)/.66)
        W=measured["wrists"]
        E=measured["elbows"]
        paths=[]
        ex=measured["avoid"]
        mag=np.linalg.norm(ex,axis=1)
        envelope=maximum_filter1d(mag,size=15,mode="nearest")
        direct=smooth(ex,3.2)
        direct*=np.minimum(2.25,envelope/np.maximum(.025,np.linalg.norm(direct,axis=1)))[:,None]
        for side in ("left","right"):
            j=int(side=="right")
            move=np.ones(len(t))
            if side in sides:
                move=1.-near
            else:
                move=1.-.50*near
            coeff=np.concatenate((W[:,j],E[:,j]*.66),axis=1)
            rhs=np.c_[measured["outward"][:,j]*.078*move[:,None],
                      measured["outward"][:,j]*.034*(.48+.52*move[:,None])]
            x=least(coeff,rhs)
            x[:,[not names[v].startswith(side+"_") for v in cols]]=0.
            paths.append(x)
        widen=paths[0]+paths[1]
        protective=fade((grasp-.78-t)/.62)
        post=fade((t-max(grasp+.68,lift+.19))/.56)
        early=fade((grasp-.23-t)/.68)
        free=np.ones_like(early)
        # Explicitly sample safety/interaction tradeoffs.
        for label,out,w,lead in [
                ("depart",widen,protective,.12),("depart_wide",widen*1.64,protective,.10),
                ("early",widen,early,.12),("early_wide",widen*1.55,early,.14),
                ("elbow",widen,free,.08),("elbow_wide",widen*1.65,free,.08),
                ("protect",widen+direct,protective,.1),("protect2",direct*1.57,protective,.13),
                ("after",direct*1.25,post,.08),("after2",direct*2.,post,.18),
                ("both",widen+direct,protective+post,.1),("both2",widen+direct*1.66,early+post,.11),
                ("avoid",direct*1.37,free,.09),("anticipate",direct*1.55,free,.23)]:
            add(label,out,w,label,lead)
    else:
        sg={"plus":1.,"minus":-1.}[mode]
        scale=np.array([1.,1.,1.,.16,.16,.16])
        if focus=="acquire":
            B=measured["J"]*scale[None,None,:,None]
            segment=fade((t-grasp+1.39)/.79)*fade((lift+1.48-t)/.87)
            # Twelve independent marker displacements for a bilateral grasp.
            # Also include independent waist roll and pitch responses.
            probes=[]
            for j,s in enumerate(sides):
                for k,dim in enumerate(("x","y","z","rx","ry","rz")):
                    step=np.zeros(B.shape[:-1])
                    step[:,j,k]=sg*(.065 if k<3 else .24)*scale[k]
                    probes.append((s+"_"+dim,least(B,step)))
            for tag in ("roll","pitch","yaw"):
                raw=np.zeros_like(cur)
                pos=next(i for i,j in enumerate(cols) if names[j].startswith("waist_"+tag))
                raw[:,pos]=sg*.135
                probes.append(("waist_"+tag,raw))
            if len(sides)==1:
                for k in range(5):
                    step=np.zeros(B.shape[:-1])
                    step[:,0,k]=sg*(.09 if k<3 else .32)*scale[k]
                    probes.append(("whole_"+str(k),least(B,step,move_waist=True)))
            for key,val in probes[:14]:
                add(key,val,segment,key)
        else:
            B=measured["P"]*scale[None,None,:,None]
            signals=("x","y","z","rx","ry","rz")
            if focus=="settle":
                interval=fade((t-t[-1]+1.52)/.69)
                slope=np.clip((t-t[-1]+.33)/.46,-1.,1.)
                pos,angle=.035,.155
            else:
                interval=fade((t-max(lift+.08,grasp+.50))/.66)
                slope=np.clip(2*(t-lift-.20)/max(.75,t[-1]-lift-.48)-1.,-1.,1.)
                pos,angle=.085,.26
            for term,gate in (("offset",interval),("slope",interval*slope)):
                for k,key in enumerate(signals):
                    v=np.zeros(B.shape[:-1])
                    v[:,:,k]=sg*(pos if k<3 else angle)*scale[k]
                    edit=term+"_"+key
                    add(edit,least(B,v,move_waist=True),gate,edit)
            for tag in ("roll","pitch"):
                raw=np.zeros_like(cur)
                pos=next(i for i,j in enumerate(cols) if names[j].startswith("waist_"+tag))
                raw[:,pos]=sg*.088
                add("waist_"+tag,raw,interval,tag)
    assert len(opts)==16
    assert all(np.isfinite(a).all() and np.abs(a).max()<=.400001 and
               abs(a[:,cols[waist]]).max()<=.2 and not a[:4].any() for a,_ in opts.values())
    return opts,names,info


def run(assets,records,history,output,mode,seed):
    def propose(refs,c,rec,manifest,blocks,limits):
        b,=[x for x in blocks if x["variant"]=="paired"]
        return make(refs,c,rec,manifest,b,mode)
    run_proposals(assets,records,history,output,seed,propose,__doc__,early_ramp=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","records","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    p.add_argument("--mode",choices=["plus","minus","clearance"],required=True)
    p.add_argument("--seed",type=int,required=True)
    run(**vars(p.parse_args()))
