"""Use the first geometry failures of free-body executions to re-plan commands.

The simulation asset has sparse body coverage. Recover collision normals from
the independent registered geometry, allow changes only in the two arms and
keep uncorrectable body/environment conflicts in the report. One shared solve
handles the whole recording, including the walk-in and departure. A separate
end-window test checks whether reducing commanded motion helps settling.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import maximum_filter1d

from .carry_refinement import dataset, rank, fade, smooth
from .contact_score import load_episode, hand_body
from .grip_clock import measured_grip
from .reference_diagnostics import RegisteredModel, digest


def projection(m, c, dofs, carrying, buffer, conflicts, now):
    """Half-space displacement for each overlap, in actual joint coordinates."""
    pairs={}
    for hit in m.d.contact:
        a,b=int(hit.geom1),int(hit.geom2)
        if hit.dist>=-1e-6 or not m.enabled(a) or not m.enabled(b):
            continue
        kind=sorted((m.kinds[a],m.kinds[b]))
        if "robot" not in kind:
            continue
        bodies=[m.m.body(m.m.geom_bodyid[g]).name for g in (a,b)]
        if kind==["robot","room"] and any("ankle" in s for s in bodies):
            continue
        if kind==["object","robot"] and any(hand_body(s,c) for s in bodies):
            continue
        pair=tuple(bodies)
        if pair in pairs and pairs[pair].dist<=hit.dist:
            continue
        pairs[pair]=hit
    out=np.zeros(len(dofs))
    if not pairs:
        return out
    def jac(bid,point):
        J=np.zeros((3,m.m.nv))
        mj.mj_jac(m.m,m.d,J,None,point,int(bid))
        return J[:,dofs]

    rows=[]
    for bodies,h in pairs.items():
        grad=np.zeros((3,len(dofs)))
        for g,sign in ((h.geom1,-1.),(h.geom2,1.)):
            if m.kinds[g]=="robot":
                grad+=sign*jac(m.m.geom_bodyid[g],h.pos)
            elif m.kinds[g]=="object" and carrying:
                for s in c["active_hands"]:
                    grad+=sign*jac(m.m.body(s+"_wrist_yaw_link").id,h.pos)/len(c["active_hands"])
        # MuJoCo's first contact-frame vector points from geom1 to geom2.
        J=h.frame[:3]@grad
        key=" / ".join(bodies)
        size=float(np.linalg.norm(J))
        old=conflicts.setdefault(key,dict(deepest_mm=0.,frames=0,first_s=float(now),last_s=float(now)))
        old["frames"]+=1
        old["first_s"]=min(old["first_s"],float(now))
        old["last_s"]=max(old["last_s"],float(now))
        if old["deepest_mm"] < -1000*h.dist:
            old.update(deepest_mm=float(-1000*h.dist),time_s=float(now),derivative_m_per_rad=size,
                       geoms=[m.m.geom(int(g)).name for g in (h.geom1,h.geom2)])
        if size>.025:
            rows.append((J,min(.12,-h.dist+buffer)))
    # Damped projection on violated constraints. Avoid the oscillation of
    # solving the same contact repeatedly as an equality.
    for _ in range(3):
        for J,goal in rows:
            out+=J*max(0.,goal-J@out)/(J@J+.055**2)
    return out/np.maximum(1.,np.max(np.abs(out))/.26)


def correct(m,c,best,t,names,cols,joints):
    dofs=m.m.jnt_dofadr[joints]
    cases=[]
    for row,event in best["cases"]:
        z=load_episode(best["path"],row)
        order=[z["joint_names"].tolist().index(n)+7 for n in names]
        ix=np.argmin(np.abs(z["time"][:,None]-t[None,:]),axis=0)
        conflicts={}
        change=np.zeros((len(t),len(cols)))
        poses=z["object_pose_wxyz"]
        force=np.linalg.norm(z["object_hand_force"],axis=2)
        acquired=np.ones(len(poses),bool)
        for side in c["active_hands"]:
            start=7*int(side=="right")
            acquired&=force[:,start:start+7].sum(1)>.1
        for j,i in enumerate(ix):
            if t[j]>z["time"][-1]+.02:
                break
            q=np.r_[z["qpos"][i,:7],z["qpos"][i,order]]
            m.pose(q,poses[i],names)
            change[j]=projection(m,c,dofs,acquired[i],.022,conflicts,t[j])
        # Extend local corrections across neighboring frames before smoothing.
        # Use a coherent vector at each time, never independent joint peaks.
        mag=np.linalg.norm(change,axis=1)
        env=maximum_filter1d(mag,9,mode="nearest")
        w=smooth(change,2.5)
        w*=np.minimum(2.8,env/np.maximum(.015,np.linalg.norm(w,axis=1)))[:,None]
        x=smooth(w,2.2)
        cases.append(dict(adjust=x,diagnostic=dict(slot=row["slot"],conflicts=conflicts,
                     duration_s=float(z["time"][-1]),max_step_rad=float(abs(x).max()))))
    return np.mean([s["adjust"] for s in cases],axis=0),[s["diagnostic"] for s in cases]


def plan(refs,c,records,manifest,best):
    m=RegisteredModel(refs,c)
    t,q,obj,names=m.load()
    assert names==best["names"]
    timing=measured_grip(records,manifest,c,t,obj)
    begin=t[timing["closure_frame"]]
    cols=np.array([k for k,n in enumerate(names[:29]) if any(w in n for w in ("shoulder","elbow","wrist"))])
    assert len(cols)==14
    joints=np.array([m.m.joint(names[k]).id for k in cols])
    lo,hi=m.m.jnt_range[joints].T
    a=best["arms"]
    b=best["hands"]
    delta,reported=correct(m,c,best,t,names,cols,joints)
    # A smooth ramp avoids changing the reset pose or the first command.
    early=fade((t-.10)/.25)
    minimum=np.maximum(-.396,lo-q[:,cols+7])
    maximum=np.minimum(.396,hi-q[:,cols+7])
    before=fade((begin-.54-t)/.49)
    def update(gain=1.,duration=0.,end_weight=1.,pin=False):
        out=a.copy()
        off=delta*early[:,None]*gain
        if pin:
            off*=before[:,None]
        x=a[:,cols]+off
        if duration:
            # Flatten the arm motion in the approach to the reference endpoint.
            # Object target, reference horizon and rest test stay immutable.
            command=x+q[:,cols+7]
            end=np.median(command[t>=t[-1]-.25],axis=0)
            blend=fade((t-t[-1]+duration)/(duration*.55))
            x=x+np.clip(end-command,-.16,.16)*(end_weight*blend[:,None])
        out[:,cols]=np.clip(x,minimum,maximum)
        out[t<=.10]=0.
        return out
    variants=dict(control=(np.zeros_like(a),np.zeros_like(b)),incumbent=(a,b))
    for name,params in dict(early=dict(pin=True),early_wide=dict(pin=True,gain=1.75),
                  clear=dict(),wide=dict(gain=1.75),small=dict(gain=.55),
                  settle=dict(gain=0.,duration=1.28),settle_soft=dict(gain=0.,duration=1.45,end_weight=.56),
                  settle_late=dict(gain=0.,duration=.91),late_clear=dict(gain=1.25,duration=.91),
                  edge_settle=dict(pin=True,duration=1.28),
                  still=dict(duration=1.28),still_wide=dict(duration=1.28,gain=1.75),
                  still_soft=dict(duration=1.45,end_weight=.56),
                  still_small=dict(gain=.55,duration=1.28)).items():
        variants[name]=(update(**params),b)
    assert len(variants)==16
    info=dict(clip=c["clip"],source=best["root"],source_variant=best["variant"],parent_cases=reported,
              timing=timing,first_nonzero_allowed_s=.1)
    return variants,names,info

def run(records, history, output, seed):
    sources=[dataset(job,json.loads(evt.read_text())) for job,evt in history]
    doc,refs,_=sources[0]
    assert all(r==refs and all(d[k]==doc[k] for k in ("manifest_sha256","checkpoints","sonic_sha256"))
               for d,r,_ in sources)
    result=dict(complete=False,method=__doc__,seed=seed,clips=[],manifest_sha256=doc["manifest_sha256"],
                ramp_approach="after_reset_v1",history=[dict(job=str(p),scores=digest(p/"audit/scores.json"),
                 events=digest(e)) for p,e in history])
    output.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(seed)
    for c in json.loads((refs/"manifest.json").read_text())["clips"]:
        clip=c["clip"]
        best=min([item for _,_,motions in sources for item in motions[clip].values()],key=rank)
        choices,names,info=plan(refs,c,records,doc["manifest_sha256"],best)
        perm=rng.permutation(len(choices))
        order=[list(choices)[i] for i in np.r_[perm,perm[::-1]]]
        target=output/(clip+".npz")
        np.savez(target,names=np.array(names[:29]),finger_names=np.array(names[29:]),
                 delta=np.stack([choices[k][0] for k in order]),motor=np.stack([choices[k][1] for k in order]))
        info.update(file=target.name,sha256=digest(target),variants=order)
        result["clips"].append(info)
        print(clip,info["source_variant"],len(info["parent_cases"][0]["conflicts"]),flush=True)
    result["complete"]=True
    file=output/"bank.json"
    file.write_text(json.dumps(result,indent=2,allow_nan=False))
    (output/"study.json").write_text(json.dumps(dict(copies=len(order),checkpoints=["4999"],
                      command_bank=dict(path=str(file),sha256=digest(file)))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("records",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--history",nargs=2,action="append",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run(a.records,a.history,a.output,a.seed)
