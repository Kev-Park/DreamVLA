"""Make a matched postural test when the arm command alone misses a pickup.

Use prior measured shoulder and knee errors to choose small, smooth pelvis
translations. Translate these into ankle-preserving joint commands, not pose
writes. Also test earlier settling of the command when the target finishes
nearly still. The calibrated source, episode length, base orientation,
initial state, carried-object goal and the frozen policy stay unchanged.
"""
import argparse
from pathlib import Path
import numpy as np
from .carry_refinement import fade, clamp_vec
from .contact_score import load_episode
from .coupled_patch import run_proposals
from .execution_probes import stage
from .grip_clock import measured_grip
from .reference_diagnostics import RegisteredModel
from .support_ik import SupportIK


def body_error(m,c,t,q,obj,names,base,grip):
    # Evaluate differences in the calibrated world. Do not let a pushed
    # object redefine the task or the coordinates of the desired grasp.
    sides=c["active_hands"]
    keys=["pelvis","left_knee_link","right_knee_link"]
    keys+=[f"{s}_{suffix}_link" for s in sides for suffix in ("shoulder_pitch","wrist_yaw")]
    ids=[m.m.body(n).id for n in keys]
    def sample(a,k):
        m.pose(a,obj[k],names,collisions=False)
        return m.d.xpos[ids]@m.R.T+m.t
    errors=[]
    for r,e in base["cases"]:
        z=load_episode(base["path"],r)
        idx=[z["joint_names"].tolist().index(n)+7 for n in names]
        for k in np.flatnonzero((abs(t-t[grip])<=.16)):
            j=np.argmin(abs(z["time"]-t[k]))
            if abs(z["time"][j]-t[k])<.01:
                errors.append(sample(q[k],k)-sample(np.r_[z["qpos"][j,:7],z["qpos"][j,idx]],k))
    assert len(errors)>=6
    return dict(zip(keys,np.median(errors,axis=0)))


def choices(refs,c,records,manifest,blocks,limits):
    model=RegisteredModel(refs,c)
    t,q,obj,names=model.load()
    clock=measured_grip(records,manifest,c,t,obj)
    k=clock["closure_frame"]
    grip=t[k]
    lift=t[clock["first_lift_frame"]]
    with np.load(refs/c["reference"]) as z:
        fingers=z["finger_joint_positions"].astype(float)
        assert list(z["finger_joint_names"])==limits["names"]
    base=next(b for b in blocks if b["variant"]=="incumbent")
    def get(label):
        p,=[b for b in blocks if b["variant"]==label]
        assert p["names"]==base["names"]==names
        assert np.array_equal(p["hands"],base["hands"])
        return p["arms"].astype(float)
    motion=base["arms"].astype(float)
    motor=base["hands"].astype(float)
    signed=get("direction_soft")-motion
    shield=get("shield")-motion
    pixel=get("blend")-motion
    stretch=get("direction_high")-motion
    assert abs(motion[:4]).max()==0 and abs(motor[:31]).max()==0
    solver=SupportIK(model,q,obj,names)
    assert not motion[:,solver.cols].any()
    waist=np.array([n.startswith("waist_") for n in names[:29]])
    assert sum(waist)==3
    body=q[:,7:36].astype(float)
    lo,hi=model.m.jnt_range[[model.m.joint(n).id for n in names[:29]]].T
    cap=np.where(waist,.199,.399)
    lower=np.maximum(-cap,lo-body)
    upper=np.minimum(cap,hi-body)
    sides=c["active_hands"]
    error=body_error(model,c,t,q,obj,names,base,k)
    shift=np.mean([error[s+"_knee_link"] for s in sides],axis=0)
    shift[2]=0.
    shift=clamp_vec(shift,.069)
    shoulders=[error[s+"_shoulder_pitch_link"][2] for s in sides]
    roll=0. if len(sides)<2 else np.clip((shoulders[0]-shoulders[1])/.37,-.175,.175)
    lowerz=float(np.clip(np.min(shoulders),-.092,-.026))
    roll_col=names.index("waist_roll_joint")
    mode=stage(base)
    report=dict(clip=c["clip"],source=base["root"],source_variant=base["variant"],source_cases=[
        x["data_sha256"] for x,e in base["cases"]],support_ik={},parameters={},timing=clock,
        stage=mode,active_hands=sides,grip_error_desired_minus_actual_mm={n:(d*1000).tolist()
        for n,d in error.items()},grip_height_correction_m=lowerz,knee_correction_m=shift.tolist(),
        roll_compensation_rad=float(roll))
    opts={}
    zero=np.zeros((len(t),3))
    def save(label,a,h,off,**params):
        cmd=a.copy()
        legs,proof=solver.solve(off)
        assert not cmd[:,solver.cols].any()
        cmd[:,solver.cols]=legs
        assert np.isfinite(cmd).all() and abs(cmd).max()<=.4000001 and abs(cmd[:,waist]).max()<=.2
        assert np.isfinite(h).all() and abs(h).max()<=.401 and not h[:31].any() and not cmd[:4].any()
        assert np.min(body+cmd-lo)>-.001 and np.max(body+cmd-hi)<.001
        opts[label]=(cmd,h)
        report["support_ik"][label]=proof
        report["parameters"][label]=params
    save("control",np.zeros_like(motion),np.zeros_like(motor),zero)
    save("incumbent",motion,motor,zero)
    if mode=="settle":
        # Decouple the exterior approach from the terminal elbow clearance.
        # Linear interpolation preserves the demonstration clock. Freeze
        # commands only, after the independent witness has lifted the payload.
        post=fade((t-lift-.09)/.57)
        early=1.-post
        def hold(label,delay,extent,entry=0.,exit=0.,posture=0.,blend=1.):
            a=motion+shield*(early*entry+post*exit)[:,None]
            start=max(t[-1]-extent,lift+.06)
            end=t[-1]-delay
            assert start<end
            g=fade((t-start)/(end-start))*blend
            evaltime=t[-1]-.12
            def settle(x):
                final=np.array([np.interp(evaltime,t,col) for col in x.T])
                return g[:,None]*(final-x)
            out=np.clip(a+settle(body+a),lower,upper)
            out[t<=.1]=0.
            out[:,solver.cols]=0.
            h=motor+settle(fingers+motor)
            h=np.clip(fingers+np.clip(h,-.399,.399),limits["lower"],limits["upper"])-fingers
            h[g==0]=motor[g==0]
            root=q[:,:3]
            off=settle(root)*posture
            save(label,out,h,off,entry=entry,exit=exit,start=float(start),stop=float(end),
                 anchor_s=float(evaltime),posture=posture,blend=blend)
        hold("arm_freeze",.93,1.61)
        hold("plant",.93,1.61,posture=1.)
        hold("half",.62,1.36,posture=1.)
        hold("long",1.16,1.92,posture=1.)
        hold("moderate",.94,1.70,posture=.82,blend=.7)
        hold("guard",.94,1.70,1.,1.,0.)
        hold("guard_plant",.94,1.70,1.,1.,1.)
        hold("guard_arc",.91,1.63,.81,1.26,1.)
        hold("extend",1.11,1.83,1.,1.32,1.)
        hold("extend2",.73,1.43,.91,1.41,1.)
        hold("blend",.76,1.46,.46,.80,1.)
        hold("blend_early",.85,1.5,.80,.5,1.)
        hold("terminal",.92,1.60,0.,1.3,1.)
        hold("guard_only",.92,1.60,.86,1.32,0.,0.)
    else:
        # Resolve a shortfall using the nearer shoulder and both knees.
        # Current foot positions and orientations stay the planned anchors.
        ramp=fade((t-max(1.1,grip-1.61))/.92)
        ramp*=fade((lift+1.35-t)/.94)
        long=fade((t-max(1.1,grip-2.04))/1.09)*fade((lift+2.25-t)/1.26)
        protect=fade((grip-.60-t)/.78)
        def pose(label,z=0.,xy=0.,twist=0.,fit=0.,high=0.,clear=0.,camera=0.,wide=False,lead=0.):
            span=long if wide else ramp
            if lead:
                span=np.interp(t+lead,t,span)
            off=span[:,None]*(xy*shift+np.array([0.,0.,z*lowerz]))
            a=motion+signed*fit+stretch*high+shield*(clear*protect[:,None])+pixel*camera
            a[:,roll_col]+=twist*roll*span
            a=np.clip(a,lower,upper)
            a[:4]=0.
            a[:,solver.cols]=0.
            save(label,a,motor,off,z=z,xy=xy,twist=twist,fit=fit,high=high,clear=clear,
                 camera=camera,wide=wide,lead=lead)
        pose("lower",z=.60)
        pose("deep",z=1.)
        pose("shift",xy=1.)
        pose("opposite",xy=-.64)
        pose("shift_lower",z=.68,xy=1.)
        pose("lower_arc",z=.60,xy=.50,twist=.86,wide=True)
        pose("balance",z=.50,twist=.95,fit=1.)
        pose("side",z=.48,xy=.60,twist=1.,fit=1.)
        pose("side_lead",z=.80,xy=.57,twist=1.,fit=1.,lead=.27)
        pose("fit_lower",z=.56,fit=1.)
        pose("fit_shift",xy=.78,fit=1.)
        pose("spread",z=.54,xy=.62,clear=.86,twist=.92)
        pose("spread_fit",z=.97,xy=.76,clear=.78,twist=.71,high=.78,wide=True)
        pose("picture",z=.70,xy=.75,twist=.72,camera=.78)
    assert len(opts)==16
    return opts,names,report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("assets","records","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run_proposals(a.assets,a.records,a.history,a.output,a.seed,choices,__doc__,early_ramp=True)
