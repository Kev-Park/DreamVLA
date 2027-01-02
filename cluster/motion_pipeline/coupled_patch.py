"""Coupled, bounded hand refinement for a frozen whole-body tracker.

Use four wrist markers per hand, an object-frame digit target, a shared
waist adjustment and a weaker elbow constraint during the hold. The contact
witness determines local geometry and timing. A measured executed pose
determines the linearization. Commands are smooth cubic splines with bounds
checked after smoothing. Do not edit the source, leg or object trajectories.
This is a KIT-inspired tracking experiment, not the authors' policy or code.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation

from .carry_refinement import dataset, rank, wrist_targets, smooth, fade
from .contact_score import load_episode
from .finger_command_study import fingers
from .grip_clock import measured_grip
from .reference_diagnostics import RegisteredModel,digest


def box_step(B, rhs, low, high, penalty):
    """Damped least squares with active bounds. Reassign residual to free joints."""
    n,j=len(B),B.shape[-1]
    assert low.shape==high.shape==(n,j) and np.all(low<=high)
    H=B.transpose(0,2,1)@B+np.eye(j)*penalty**2
    g=(B.transpose(0,2,1)@rhs[...,None])[...,0]
    d=np.linalg.solve(H,g[...,None])[...,0]
    y=np.clip(d,low,high)
    # Coordinate descent on the strictly convex quadratic also releases
    # joints that were clipped in the initial, unconstrained solution.
    for _ in range(10):
        for k in range(j):
            grad=(H[:,k,:]*y).sum(1)-g[:,k]
            y[:,k]=np.clip(y[:,k]-grad/H[:,k,k],low[:,k],high[:,k])
    return y


def fit_cubic(t,x):
    knots=np.r_[[t[0]]*4,np.arange(t[0]+.15,t[-1]-.08,.15),[t[-1]]*4]
    B=BSpline.design_matrix(t,knots,3).toarray()
    D=np.diff(np.eye(B.shape[1]),n=2,axis=0)
    return B@np.linalg.solve(B.T@B+.27*D.T@D+np.eye(B.shape[1])*1e-6,B.T@x)


def features(m,c,t,names,q,obj,record,block,cols,dofs):
    sides=c["active_hands"]
    axes=Rotation.from_quat(obj[:,[4,5,6,3]]).as_matrix()
    wr,rot=wrist_targets(record,obj,sides)
    sample=np.vstack((np.zeros(3),.11*np.eye(3)))
    fingerids=np.array([[record["body_names"].tolist().index(s+"_hand_"+part+"_link")
                    for part in ("thumb_2","index_1","middle_1")] for s in sides])
    goal=record["object_local_xyz"][:,fingerids]
    tips=(axes[:,None,None]@goal[...,None])[...,0]+obj[:,None,None,:3]
    # Position of the actual loaded digits, not a closed-fist target pasted
    # onto a moving prop. Each hand has its own local contact record.
    target=wr[:,:,None,:]+np.einsum("thij,kj->thki",rot,sample)
    def read(side,name):
        return m.m.body(side+"_"+name+"_link").id
    wrist=[read(s,"wrist_yaw") for s in sides]
    elbow=[read(s,"elbow") for s in sides]
    pads=[[read(s,"hand_"+k) for k in ("thumb_2","index_1","middle_1")] for s in sides]
    elbow_goal=[]
    for a,o in zip(q,obj):
        m.pose(a,o,names,collisions=False)
        elbow_goal.append(m.d.xpos[elbow]@m.R.T+m.t)
    all_obs=[]
    for row,e in block["cases"]:
        z=load_episode(block["path"],row)
        order=[z["joint_names"].tolist().index(n)+7 for n in names]
        ix=np.searchsorted(z["time"],t-.00001).clip(0,len(z["time"])-1)
        x=np.c_[z["qpos"][ix,:7],z["qpos"][ix][:,order]]
        O=z["object_pose_wxyz"][ix]
        expected=np.concatenate([target,tips,np.array(elbow_goal)[:,:,None,:]],axis=2)
        err=np.zeros_like(expected)
        J=np.zeros((*expected.shape,len(cols)))
        for k,(a,o) in enumerate(zip(x,O)):
            m.pose(a,o,names,collisions=False)
            for h,side in enumerate(sides):
                ids=[wrist[h]]*4+pads[h]+[elbow[h]]
                wrist_pts=m.d.xpos[wrist[h]]+sample@m.d.xmat[wrist[h]].reshape(3,3).T
                pts=np.vstack([wrist_pts,m.d.xpos[pads[h]],m.d.xpos[elbow[h]]])
                err[k,h]=expected[k,h]-(pts@m.R.T+m.t)
                for j,b in enumerate(ids):
                    jac=np.zeros((3,m.m.nv))
                    mj.mj_jac(m.m,m.d,jac,None,pts[j],int(b))
                    J[k,h,j]=m.R@jac[:,dofs]
        reached=t<=z["time"][-1]+.024
        motor=np.stack([np.interp(t,np.arange(len(z["actions"]))*.02,a) for a in
                        (.25*np.tanh(z["actions"][:,-6:])).T],1)
        all_obs.append((err,J,motor,reached))
    good=np.stack([a[3] for a in all_obs],axis=0)
    def med(idx):
        return smooth(np.median([a[idx] for a in all_obs],axis=0),2.5)
    return med(0),med(1),med(2),smooth(good.all(0).astype(float))


def plan(refs,c,records,manifest,best,limits):
    m=RegisteredModel(refs,c)
    t,q,obj,names=m.load()
    assert best["names"]==names
    sides=c["active_hands"]
    timing=measured_grip(records,manifest,c,t,obj)
    start=t[timing["closure_frame"]]
    lift=t[timing["first_lift_frame"]]
    with np.load(records/(c["clip"]+".npz")) as r:
        record=dict(r)
        release=t[np.flatnonzero(r["carry"])[-1]]
    with np.load(refs/c["reference"]) as z:
        motor=z["finger_joint_positions"]
        assert names[29:]==list(z["finger_joint_names"])==limits["names"]
    use=lambda n:any(n.startswith(s+"_") for s in sides) and any(w in n for w in ("elbow","shoulder","wrist"))
    cols=np.array([k for k,n in enumerate(names[:29]) if n.startswith("waist_") or use(n)])
    joints=[m.m.joint(names[k]).id for k in cols]
    n=len(cols);assert n==3+7*len(sides)
    dofs=m.m.jnt_dofadr[joints]
    err,J,act,valid=features(m,c,t,names,q,obj,record,best,cols,dofs)
    d=best["arms"];hands=best["hands"]
    waist=np.array([names[k].startswith("waist_") for k in cols])
    limit=np.where(waist,.195,.397)
    cur=d[:,cols]
    actual=q[:,cols+7]+cur
    lo,hi=m.m.jnt_range[joints].T
    lower=np.maximum(np.maximum(-.305,-limit-cur),lo-actual)
    upper=np.minimum(np.minimum(.305,limit-cur),hi-actual)
    after=np.ones_like(t) if release>t[-1]-.35 else fade((release+.63-t)/.6)
    on=fade((t-max(1.,start-1.36))/.74)*after*valid
    grasp=fade((t-start+.6)/.6)*after
    hold=fade((t-lift-.08)/.60)
    y=err.copy()
    def propose(reg=.084,gain=.94,weight=.88,waist_factor=1.,carry=.35,squeeze=0.,angle=1.,vertical=0.):
        scale=np.ones(err.shape[:-1])
        scale[:,:,0]=.68
        scale[:,:,1:4]*=angle
        scale[:,:,4:7]=weight
        scale[:,:,7]=(1.1-.89*grasp)[:,None]
        target=y.copy()
        if squeeze and len(sides)==2:
            span=record["wrist_xyz"][:,0]-record["wrist_xyz"][:,1]
            span/=np.maximum(.05,np.linalg.norm(span,axis=1,keepdims=True))
            v=Rotation.from_quat(obj[:,[4,5,6,3]]).apply(span)
            target[:,0,:7]-=v[:,None]*squeeze*grasp[:,None,None]
            target[:,1,:7]+=v[:,None]*squeeze*grasp[:,None,None]
        target[:,:,:7,2]+=vertical*grasp[:,None,None]
        rhs=(target*scale[:,:,:,None]).reshape(len(t),-1)
        B=(J*scale[:,:,:,None,None]).reshape(len(t),-1,n)
        mask=np.where(waist,waist_factor,1.)
        low=np.minimum(0.,lower*mask)
        high=np.maximum(0.,upper*mask)
        # Keep the elbow and support posture as priors while allowing the
        # wrist/hand markers to dominate as the object becomes loaded.
        move=box_step(B,rhs*gain,low,high,reg*np.where(waist,1.45,1.))
        phase=on*(1.-(1.-carry)*hold)
        step=fit_cubic(t,move*phase[:,None])
        step=np.clip(step,low,high)
        step[t<=1.]=0.
        out=d.copy()
        out[:,cols]+=step
        return out
    def motor_comp(extra=0.,shift=0.):
        gate=fade((t-max(1.,start-1.1))/.65)*after
        phase=np.stack([np.interp(t+shift,t,u) for u in motor.T],axis=1)
        wanted=(phase-motor+fingers(extra-act,t,sides,names[29:]))*gate[:,None]
        x=np.clip(motor+np.clip(wanted,-.395,.395),limits["lower"],limits["upper"])-motor
        for j,k in enumerate(names[29:]):
            if k.split("_")[0] not in sides:
                x[:,j]=0.
        x[gate<=0]=0.
        return x
    both=propose()
    comp=motor_comp()
    opposed=propose(weight=1.65,squeeze=.021,angle=.78,carry=.72,
                    vertical=-.014 if len(sides)==1 else 0.)
    variants=dict(control=(np.zeros_like(d),np.zeros_like(hands)),incumbent=(d,hands),
          wrist=(propose(weight=0.),hands),
          arms_only=(propose(waist_factor=0.),hands),coupled=(both,hands),
          coupled_soft=(propose(gain=.52,reg=.13),hands),
          coupled_large=(propose(gain=1.6,reg=.066),hands),
          whole_hold=(propose(carry=1.),hands),patch=(propose(weight=2.3,angle=.56),comp),
          preload=(both,comp),opposed=(opposed,comp),
          squeeze=(opposed,motor_comp(.055)),lag=(opposed,motor_comp(0.,-.08)),
          low=(propose(vertical=-.032,weight=1.4,carry=.65),comp),
          high=(propose(vertical=.028,weight=1.4,carry=.65),comp),
          carry_only=(d,hands))
    # Preserve the capture command exactly until transport is requested.
    variants["carry_only"]=(d+(variants["whole_hold"][0]-d)*hold[:,None],hands)
    assert len(variants)==16
    for key,(a,b) in variants.items():
        assert not a[:31].any() and not b[:31].any()
        assert np.max(np.abs(a[:,cols]))<.40 and np.max(abs(b))<=.401
        assert np.max(np.abs(a[:,cols[waist]]))<=.20
        assert np.max(lo-(q[:,cols+7]+a[:,cols]))<.001 and np.max((q[:,cols+7]+a[:,cols])-hi)<.001
    k=timing["closure_frame"]
    info=dict(clip=c["clip"],source=best["root"],source_variant=best["variant"],timing=timing,
            closure_s=float(start),active_hands=sides,hand_error_mm=(1000*err[k,:,0]).tolist(),
            digit_error_mm=(1000*err[k,:,4:7]).tolist(),waist_names=[names[j] for j in cols[waist]],
            waist_pose_at_grip={key:a[k,cols[waist]].tolist() for key,(a,b) in variants.items()})
    return variants,names,info

def run(assets, records, history, output, seed):
    def propose(refs,c,records,manifest,blocks,limits):
        best=min(blocks,key=rank)
        return plan(refs,c,records,manifest,best,limits)
    run_proposals(assets,records,history,output,seed,propose,__doc__)


def run_proposals(assets,records,history,output,seed,proposal,method,*,pairs=1,early_ramp=False):
    """Verify archive identity, mirror slot order and seal each command bank."""
    sources=[dataset(job,json.loads(evt.read_text())) for job,evt in history]
    doc,refs,_=sources[0]
    assert all(r==refs and all(d[k]==doc[k] for k in ("manifest_sha256","checkpoints","sonic_sha256"))
               for d,r,_ in sources)
    bundle=json.loads(assets.read_text())
    assert Path(bundle["reference_dir"]).resolve()==refs.resolve()
    proof=bundle["full_pickup_validation"]
    assert digest(proof["path"])==proof["sha256"]
    checks=json.loads(Path(proof["path"]).read_text())
    result=dict(complete=False,method=method,seed=seed,clips=[],manifest_sha256=doc["manifest_sha256"],
                coupled="waist_wrist_v1",history=[dict(job=str(p),scores=digest(p/"audit/scores.json"),
                 events=digest(e)) for p,e in history])
    if early_ramp:
        result["ramp_approach"]="after_reset_v1"
    output.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(seed)
    for c in json.loads((refs/"manifest.json").read_text())["clips"]:
        clip=c["clip"]
        blocks=[item for _,_,motions in sources for item in motions[clip].values()]
        item,=[r for r in checks["clips"] if r["clip"]==clip]
        p=Path(item["probe_report"]["path"])
        assert digest(p)==item["probe_report"]["sha256"]
        limits=json.loads(p.read_text())["finger_target_limits_rad"]
        choices,names,info=proposal(refs,c,records,doc["manifest_sha256"],blocks,limits)
        assert "control" in choices and 1<=len(choices)<=16
        assert pairs>=1 and len(choices)*pairs<=16
        perm=np.concatenate([rng.permutation(len(choices)) for _ in range(pairs)])
        order=[list(choices)[i] for i in np.r_[perm,perm[::-1]]]
        target=output/(clip+".npz")
        np.savez(target,names=np.array(names[:29]),finger_names=np.array(names[29:]),
                 delta=np.stack([choices[k][0] for k in order]),motor=np.stack([choices[k][1] for k in order]))
        info.update(file=target.name,sha256=digest(target),variants=order)
        result["clips"].append(info)
        print(clip,info["source_variant"],len(order),flush=True)
    result["complete"]=True
    file=output/"bank.json"
    file.write_text(json.dumps(result,indent=2,allow_nan=False))
    (output/"study.json").write_text(json.dumps(dict(copies=len(order),checkpoints=["4999"],
                      command_bank=dict(path=str(file),sha256=digest(file)))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets",type=Path)
    p.add_argument("records",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--history",nargs=2,action="append",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run(a.assets,a.records,a.history,a.output,a.seed)
