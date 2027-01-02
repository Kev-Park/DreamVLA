"""Revise only the free reach of a frozen tracker using synchronized camera evidence.

Original video -> estimated human elbow and wrist pixels. Executed G1
states -> camera residual -> damped two-arm Jacobian. Bound step size
in metres at each measured depth. Compare raw and endpoint-aligned residuals,
and retain the original depth, physical target, root and motor trajectory.
Deliberately test the interaction with an earlier clearance correction.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import mujoco as mj

from .carry_refinement import smooth,fade
from .coupled_patch import box_step,fit_cubic,run_proposals
from .execution_probes import core
from .grip_clock import measured_grip
from .reference_diagnostics import RegisteredModel,digest


def camera_targets(refs,c,t):
    def one(name):
        p,=[Path(k) for k in c["capture_inputs"] if Path(k).name==name]
        assert digest(p)==c["capture_inputs"][str(p)]
        return p
    camera=json.loads(one("audit.json").read_text())["camera"]
    eye=np.array(camera["position"])
    R=np.array(camera["camera_to_world_rotation"])
    K=np.array(camera["intrinsics"])
    with np.load(one("view_inputs.npz"),allow_pickle=False) as z:
        x=z["camera_joints"].astype(float)@z["K"].astype(float).transpose(0,2,1)
        uv=x[:,:,:2]/x[:,:,2:]
    with np.load(refs/c["reference"]) as z:
        s=z["source_video_time_s"] if "source_video_time_s" in z else t
    u=s*30
    assert u.min()>=0 and u.max()<len(x)+1.e-6
    k=u.astype(int).clip(0,len(x)-1)
    a=uv[k]+(uv[(k+1).clip(0,len(x)-1)]-uv[k])*(u-k)[:,None,None]
    return eye,R,K,smooth(a,1.9)


def fit(refs,c,records,manifest,blocks,limits):
    b,=[x for x in blocks if x["variant"]=="incumbent"]
    early,=[x for x in blocks if x["variant"]=="both2"]
    gentle,=[x for x in blocks if x["variant"]=="elbow"]
    m=RegisteredModel(refs,c)
    t,q,obj,names=m.load()
    assert b["names"]==early["names"]==gentle["names"]==names
    for a in (gentle,early):
        assert np.array_equal(a["hands"],b["hands"])
    sides=c["active_hands"]
    clock=measured_grip(records,manifest,c,t,obj)
    j=clock["closure_frame"]
    reach=t[j]
    lift=t[clock["first_lift_frame"]]
    eye,R,K,uv=camera_targets(refs,c,t)
    cols=np.array([i for i,n in enumerate(names[:29]) if any(v in n for v in ("elbow","wrist","shoulder"))])
    assert len(cols)==14
    jointids=[m.m.joint(names[k]).id for k in cols]
    dofs=m.m.jnt_dofadr[jointids]
    measured=core(m,c,t,names,b,jointids)
    arms=b["arms"]
    motor=b["hands"]
    limits=m.m.jnt_range[jointids]
    lo=np.maximum(-.399,limits[:,0]-q[:,cols+7])
    hi=np.minimum(.399,limits[:,1]-q[:,cols+7])
    landmarks=[(s,name,m.m.body(s+"_"+name+"_link").id,k+int(s=="right"))
              for s in sides for name,k in (("wrist_yaw",20),("elbow",18))]
    human=uv[:,[p[-1] for p in landmarks]]
    pos=np.empty((len(t),len(landmarks),3))
    J=np.empty((len(t),len(landmarks),3,len(cols)))
    orientation=np.empty((len(t),len(sides),3,len(cols)))
    for i,(pose,o) in enumerate(zip(measured["q"],measured["o"])):
        m.pose(pose,o,names,collisions=False)
        for h,(s,name,bid,_) in enumerate(landmarks):
            p,w=np.zeros((2,3,m.m.nv))
            mj.mj_jacBody(m.m,m.d,p,w,bid)
            pos[i,h]=m.R@m.d.xpos[bid]+m.t
            J[i,h]=R.T@m.R@p[:,dofs]
            if name=="wrist_yaw":
                orientation[i,sides.index(s)]=m.R@w[:,dofs]
    pin=(pos-eye)@R@K.T
    depth=pin[:,:,2:3]
    assert np.min(depth)>.1
    current=pin[:,:,:2]/depth
    diff=smooth(human-current,2.)
    # Align the demonstrated and observed endpoints along actual image arc.
    arc=np.cumsum(np.linalg.norm(np.diff(human,axis=0),axis=2),axis=0)
    f=np.concatenate((np.zeros_like(arc[:1]),arc),axis=0)
    u=(f/np.maximum(f[j],1.)).clip(0.,1.)[:,:,None]
    anchored=diff-((1-u)*diff[0]+u*diff[j])
    cross=early["arms"]-arms
    alt=gentle["arms"]-arms
    result=dict(control=(np.zeros_like(arms),np.zeros_like(motor)),incumbent=(arms,motor))
    info=dict(clip=c["clip"],source=b["root"],source_variant=b["variant"],timing=clock,
              active_hands=sides,measured_slot=measured["rep"],measured_sha256=measured["rep_sha"],
              landmarks=[x[1] for x in landmarks],closure_s=float(reach),
              mean_wrist_approach_px=float(np.linalg.norm(diff[:j,::2],axis=2).mean()),edits={})

    def add(label,amount,align,xy=1.,elbow=.45,offset=.52,guard=0.,tail=0.,rad=.095):
        raw=align*anchored+(1.-align)*diff
        shift=np.zeros_like(pos)
        shift[:,:,:2]=raw*np.array([xy,1.])
        # Tangential displacement in camera metres using measured robot depth.
        step=(shift @ np.linalg.inv(K).T)*depth
        step/=np.maximum(1.,np.linalg.norm(step,axis=2,keepdims=True)/rad)
        w=np.ones((1,len(landmarks),3))
        w[:,1::2]*=elbow
        Jpos=(J*w[:,:,:,None]).reshape(len(t),-1,len(cols))
        D=np.concatenate((Jpos,.105*orientation.reshape(len(t),-1,len(cols))),axis=1)
        rhs=np.concatenate(((step*w).reshape(len(t),-1),np.zeros((len(t),len(sides)*3))),axis=1)
        base=arms[:,cols].copy()
        if guard:
            start=fade((reach-1.11-t)/.62)
            base+=start[:,None]*(cross if guard>0 else alt)[:,cols]*abs(guard)
        if tail:
            after=fade((t-max(reach+.69,lift+.22))/.70)
            base+=after[:,None]*tail*cross[:,cols]
        base=np.clip(base,lo,hi)
        dx=box_step(D,rhs*amount,lo-base,hi-base,np.full(len(cols),.073))
        delta=fit_cubic(t,dx)
        envelope=fade((t-.12)/.38)*fade((reach-offset-t)/.60)
        cmd=arms.copy()
        cmd[:,cols]=np.clip(base+delta*envelope[:,None],lo,hi)
        cmd[:4]=0.
        result[label]=(cmd,motor)
        info["edits"][label]=dict(arc_alignment=align,horizontal=xy,elbow=elbow,gain=amount,
             end_before_grip_s=offset,early_guard=guard,late_guard=tail,limit_m=rad,
             max_offset_rad=float(abs(cmd-arms).max()))
    add("camera",1.,0.)
    add("damped",.46,0.)
    add("height",1.,0.,xy=0.)
    add("raise",1.46,.28,xy=.18,elbow=.18,offset=.37,rad=.114)
    add("arc",1.,1.)
    add("arc_soft",.51,1.)
    add("blend",.83,.54,elbow=.72)
    add("buffer",1.,.43,offset=1.08)
    add("free_path",.72,.50,xy=.36,guard=-1.)
    add("entry",.60,.32,xy=.12,guard=1.)
    add("entry2",1.,.32,xy=.14,guard=.65,offset=.80)
    add("shield",.67,.35,xy=.06,guard=.88,tail=.57)
    add("return",.68,.33,xy=.12,guard=1.,tail=1.)
    add("guard_pair",0.,0.,guard=1.,tail=1.)
    assert len(result)==16 and all(np.isfinite(a).all() and not a[:4].any() and
           np.max(abs(a))<=.4 for a,h in result.values())
    return result,names,info


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","records","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run_proposals(a.assets,a.records,a.history,a.output,a.seed,fit,__doc__,early_ramp=True)
