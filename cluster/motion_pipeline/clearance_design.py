"""Refit the command proposals using only completed calibration cohorts.

This is derivative-free tuning in command space. It never updates a policy,
modifies an evaluation environment or changes the pickup criteria. Every
candidate is ranked over *all* its slots, including early terminations.
Retain controls and reserve separate launches for confirmation.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .paired_refinement import load
from .reference_diagnostics import digest


def scores(s,r,e):
    geo=s["geometry"]
    contact=geo["over_depth_samples"]["other"]/geo["samples"]
    body,digits=geo["max_depth_mm"]
    clear=geo["passed"]
    w=s["video"]["wrist"]
    gap=s.get("table_approach")
    tail=s["tail"]
    residual=max(tail["peak_m_s"]/.05,tail["peak_rad_s"]/.25,tail["drift_m"]/.01)
    stable=min(1.,1./max(1.,residual))
    lift=e["longest_event_s"]
    close=r["carry_joint"]
    timeout=r["complete_episode"]
    error=r["end_error_m"]
    full=s["all_pass"] and e["full_event"]
    visibility=min(2.,w["raw_px"]/80.+(w["approach_px"] or 100.)/125.)
    beauty=1.55-.70*visibility-.16*min(3.,s["continuity"]["arm"]["rms_jerk_rad_s3"]/400.)
    if gap:
        beauty-=min(1.,max(0.,(38.-gap["median_mm"])/38.))*.48
        beauty-=.52*gap["fraction_below_15mm"]
    geom=(.76*clear+.24*r["native_pass"]-.43*min(2.,max(0.,digits-2.5)/4.)
          -.72*(1.-np.exp(-body/10.))-.76*contact-.74*min(1.8,body/85.))
    contact_score=(.43*r["grasp_window_contact"]+.55*float(e["first_all_contact_s"] is not None)
         +.75*min(1.,e["mean_patch_recall"])+.65*e["full_event"]+.91*min(1.,lift/1.4)
         +.56*min(1.,lift/.4)-.25*min(1.,e["maximum_early_shift_mm"]/130.))
    transport=(2.15*close+.70*r["carry_contact"]+.59*s["transport_before_stability"]
        +.78*max(0.,1.-error/.25)+.47*min(1.,e["longest_event_s"]/3.))
    complete=(.87*r["task_pass"]+stable*min(1.,close*1.33)*.64+.57*timeout)
    return np.asarray([contact_score,transport,complete,geom,beauty,float(full)])

def read_calibration(job,events,screen,proof):
    raw,audit,report,ref,bank,receipt=load(job)
    e=json.loads(events.read_text())
    g=json.loads(screen.read_text())
    p=json.loads(proof.read_text())
    assert e["complete"] and g["complete"] and p["complete"] and g["dense_geometry"]
    assert g["jobs"][job.name]["report"]==e["jobs"][job.name]==p["report_sha256"]==audit["report_sha256"]
    assert g["jobs"][job.name]["audit"]==digest(job/"audit/scores.json")
    assert p["command_sha256"]==digest(receipt)
    assert list(report["checkpoints"])==["4999"] and not report["body_prescribed"]
    by={s["sha256"]:s for s in g["cases"] if s["job"]==job.name}
    events_by={x["case_sha256"]:x for x in e["trials"] if x["job"]==job.name}
    assert len(by)==len(events_by)==len(audit["rows"])==len(p["entries"])
    spec={b["clip"]:b for b in bank["clips"]}
    results=defaultdict(lambda:defaultdict(list))
    for r in audit["rows"]:
        clip=r["clip"]
        s=by[r["data_sha256"]]
        event=events_by[r["data_sha256"]]
        label=r["variant"]
        assert s["variant"]==label==event["variant"] and s["slot"]==r["slot"]==event["slot"]
        assert s["geometry"]["samples"]==r["frames"] and s["all_pass"]==r["all_pass"]
        assert r["all_pass"]==(r["task_pass"] and r["native_pass"] and s["geometry"]["passed"])
        settings=spec[clip]["parameters"][label]
        if settings is None:
            continue
        results[clip][label].append((r,event,s))
    rows={}
    scene={s["clip"]:s for s in json.loads((ref/"manifest.json").read_text())["clips"]}
    for clip,c in spec.items():
        rows[clip]=[]
        with np.load(ref/scene[clip]["reference"]) as z:
            target=z["object_pose_wxyz"][-1,:3]
        for label,v in results[clip].items():
            assert len(v)>=2
            w=np.stack([scores(s,r,e) for r,e,s in v])
            reach=[x["wrist_world_mm"] for r,e,s in v for x in r["preclose"].values()]
            finish=[]
            for r,e,s in v:
                if r["complete_episode"] and e["full_event"] and r["carry_contact"]>.7:
                    assert digest(raw/r["data"])==r["data_sha256"]
                    with np.load(raw/r["data"]) as z:
                        finish.append(z["object_pose_wxyz"][-1,:3]-target)
            rows[clip].append(dict(job=job.name,label=label,params=c["parameters"][label],
                hold=np.median(finish,axis=0) if finish else np.zeros(3),
                metric=w,success=bool(w[:,-1].any()),contact=sum(e["full_event"] for r,e,s in v),
                completion=sum(r["complete_episode"] for r,e,s in v),
                miss=np.median(reach,axis=0) if reach else np.zeros(3),
                gap=np.mean([(s["table_approach"] or {}).get("median_mm",500.) for r,e,s in v]),
                hashes=[r["data_sha256"] for r,e,s in v]))
    source=[Path(x["job"]).name for x in bank["history"]]
    return spec,source,rows,dict(job=job.name,proof=digest(proof),bank=digest(receipt),
                                events=digest(events),screen=digest(screen))


def proposals(rows,stage,rng,generation,bilateral):
    # x has engineering units. The two clock coordinates are seconds. All
    # others scale a bounded, smoothed change computed by clearance_search.
    scale=dict(start=.17,stop=.18,arc=.29,idle=.23,rise=.35,high=.45,open=.3,outer=.27,
         away=.31,elbow=.23,project=.28,pose=.25,inside=.19,height=.24,
         lift=.32,extend=.27,payload=.44,level=.45,tuck=.29,
         capture_x=.23,capture_y=.22,capture_z=.23,hold_x=.26,hold_y=.26,hold_z=.26)
    if bilateral:
        scale.update(span=.44,seat=.29,retain=.45,hook=.046)
    else:
        scale.update(free_side=.25)
    if stage=="settle":
        scale.update(quiet=.12,anchor=.17)
    cols=list(scale)
    widths=np.array(list(scale.values()))
    def normal(z):
        return np.array([z.get(k,0.) for k in cols])/widths
    def bound(a):
        x=dict(zip(cols,(a*widths).clip(-2.35,2.35).tolist()))
        if "hook" in x:
            x["hook"]=float(np.clip(x["hook"],-.09,.19))
        if stage=="settle":
            x["quiet"]=float(np.clip(x["quiet"],.67,1.30))
            x["anchor"]=float(np.clip(x["anchor"],.025,min(.99,x["quiet"]-.015)))
        return {k:round(x[k],6) for k in cols if abs(x[k])>.000001}
    w=np.array(dict(settle=[.51,.88,1.15,1.42,.85,4.7],transport=[.71,1.10,.92,1.12,.65,4.7],
             acquire=[1.25,.97,.68,.72,.56,4.7])[stage])
    def value(r,weight):
        scores=r["metric"]@weight
        return float(scores.mean()-.25*scores.std())
    # A repeated recipe must carry the weight of its misses in earlier
    # batches. Avoid treating the luckiest batch as a new command.
    combined=defaultdict(list)
    for row in rows:
        combined[tuple(normal(row["params"]).round(7))].append(row)
    def collapse(group):
        return dict(group[0],metric=np.concatenate([s["metric"] for s in group]),
               hashes=[v for s in group for v in s["hashes"]],
               miss=np.median([s["miss"] for s in group],axis=0),
               hold=np.median([s["hold"] for s in group],axis=0),
               gap=float(np.mean([s["gap"] for s in group])),
               completion=sum(u["completion"] for u in group),
               contact=sum(u["contact"] for u in group))
    rows=sorted([collapse(g) for g in combined.values()],key=lambda r:-value(r,w))
    first=rows[0]
    selected={}
    def propose(name,proposal):
        if len(selected)<13:
            px=bound(normal(proposal))
            if px not in selected.values():
                selected[name]=px
    params=first["params"]
    propose("repeat",params)
    groups=[u for u in rows if u["contact"]>=1]
    # If clearance editing systematically loses the grasp, estimate how
    # much additional reach the NEW equilibrium needs, in the world frame.
    # Preserve the change of approach and vary near-contact motion only.
    weak=len(groups)<.25*len(rows)
    if bilateral and generation==2:
        # Isolate contact span, loaded-digit flexion and delayed narrowing
        # of the hands. Preserve the approach and arm channel for the
        # digit-only condition. Zero is the unmodified motor trajectory.
        for j,(span,seat,late,hook) in enumerate([
                (.67,0.,0.,0.),(1.22,0.,0.,0.),(1.78,0.,0.,0.),
                (0.,0.,0.,.14),(0.,0.,.93,0.),(.85,0.,.73,0.),
                (.81,0.,0.,.14),(1.21,0.,.52,.14),
                (.78,.61,0.,.0),(1.23,1.02,0.,.09)]):
            propose("grip%02d"%j,dict(params,span=span,seat=seat,retain=late,hook=hook))
    elif stage=="settle" and weak and generation==2 and not bilateral:
        # Moving the non-reaching arm throughout an approach can translate
        # the loaded shoulder. Localize the change to the grasp window.
        for j,(amount,free,x) in enumerate([
              (.61,0.,0.),(.61,.32,0.),(.61,.67,0.),(.61,1.,0.),
              (.51,.52,.17),(.68,.52,.09),(.74,.34,.22),
              (.82,.47,.34),(.64,.29,-.12),(.57,.45,.35)]):
            propose("local%02d"%j,dict(start=.88*amount,arc=amount,stop=.57*amount,
                  free_side=free,capture_x=x,quiet=1.05,anchor=.58))
    elif weak and generation<3:
        misses=[r for r in rows if r["completion"]>=1 and not r["contact"]]
        pick=min(misses or rows,key=lambda r:-value(r,np.array([.2,.2,.25,1.,.27,4.])))
        residual=-np.median([r["miss"] for r in misses or rows],axis=0)/70.
        residual=np.clip(residual,-1.74,1.74)
        for j,alpha in enumerate([.49,.86,1.15,1.48]):
            x=dict(pick["params"])
            for dim,a in zip("xyz",residual):
                k="capture_"+dim
                x[k]=x.get(k,0.)+alpha*a
            propose("return%d"%j,x)
        if stage=="settle":
            # Isolate transport from free motion, with the idle arm held
            # out of the hip. A shallow ramp tests the transition near
            # which the tracked torso stops compensating for early drift.
            for j,beta in enumerate([.34,.52,.67,.78]):
                propose("fade%d"%j,dict(start=beta,arc=.76*beta,idle=.37,
                        quiet=1.04,anchor=.62,stop=.41,away=.5,elbow=.015))
        else:
            for j,beta in enumerate([.035,.20,.39]):
                propose("fade%d"%j,{k:v*(beta if k not in ("away","payload","outer","lift") else .41)
                                    for k,v in params.items()})
    if first["gap"]<50 and stage=="settle":
        # A pitched hand can scrape a table while its wrist is above the
        # human wrist. Test the lever about the wrist independently.
        for j,beta in enumerate([.40,.88,1.55] if generation<=2 else []):
            z=dict(params)
            z["level"]=z.get("level",0.)+beta
            z["tuck"]=z.get("tuck",0.)+.16*beta
            propose("level%d"%j,z)
        for j,beta in enumerate([.27,.55,.92] if generation<=2 else []):
            z=dict(params)
            for dim,a in zip("xyz",np.clip(-first["hold"]/.070,-.82,.82)):
                z["hold_"+dim]=z.get("hold_"+dim,0.)+beta*a
            propose("bring%d"%j,z)
        if generation==2:
            for j,angle in enumerate([.62,.89,1.15]):
                z=dict(params)
                z.update(level=angle,tuck=.14,quiet=.92,anchor=.65)
                z["away"]=z.get("away",0.)-.13
                z["capture_x"]=z.get("capture_x",0.)-.12
                propose("arc%d"%j,z)
    if stage!="settle" and not bilateral and generation<=2:
        # Allow the carry to change without putting acquisition at risk.
        for j,label in enumerate(("lift","payload","away")):
            x=dict(params)
            x[label]=x.get(label,0.)+(.78 if j!=1 else .97)
            propose("late%d"%j,x)
    # Multi-output local ridge model. Pool complete repeats, never the best
    # single environment. Use short exploratory steps and a few mixed edits.
    X=np.array([normal(r["params"]) for r in rows])
    Z=np.stack([r["metric"].mean(0)-.25*r["metric"].std(0) for r in rows])
    assert np.isfinite(X).all() and np.isfinite(Z).all()
    size=len(cols)
    centre=X[0]
    sd=max(.38,1.-.10*generation)
    candidates=[]
    for i in range(1100):
        k=rng.choice(min(6,len(rows))) if i%3==1 else 0
        y=X[k].copy()
        if i%4==2:
            y+=rng.uniform(.14,.80)*(X[rng.integers(min(8,len(rows)))]-y)
        mask=rng.choice(size,size=rng.integers(1,7),replace=False)
        y[mask]+=sd*rng.normal(size=len(mask))*rng.uniform(.29,1.4)
        candidates.append(normal(bound(y)))
    pool=np.stack(candidates)
    novel=np.min(np.linalg.norm(pool[:,None]-X,axis=2),axis=1)
    sims=np.exp(-np.minimum(np.sum((X-centre)**2,axis=1),60.)/35.)
    sims/=sims.sum()
    x0=sims@X
    z0=sims@Z
    jac=np.linalg.solve((X-x0).T@(sims[:,None]*(X-x0))+.22*np.eye(size),
                         (X-x0).T@(sims[:,None]*(Z-z0)))
    linear=(pool-x0)@jac+z0
    dist=np.sum((pool[:,None]-X)**2,axis=2)
    K=np.exp(-(dist-dist.min(1,keepdims=True))/4.6)
    local=(K@Z)/K.sum(1,keepdims=True)
    for j in range(26):
        if len(selected)>=13:
            break
        direction=w*rng.uniform(.5,1.5,size=len(w))
        if j%3==0:
            direction[3:5]*=1.85
        # The extrapolator never gets to predict a passing trial.
        Y=.53*linear+.47*local
        Y[:,-1]=local[:,-1]
        explore=np.minimum(novel,2.)*rng.uniform(.10,.63)
        value_next=Y@direction+explore-.09*novel**2
        current=np.stack([normal(x) for x in selected.values()])
        away=np.min(np.linalg.norm(pool[:,None]-current,axis=2),axis=1)
        value_next[(away<.78*sd)|(novel<.28*sd)]=-np.inf
        k=np.argmax(value_next)
        assert np.isfinite(value_next[k])
        propose("adapt%02d"%j,bound(pool[k]))
    assert len(selected)==13
    log=[dict(job=r["job"],label=r["label"],score=value(r,w),hashes=r["hashes"]) for r in rows]
    return selected,dict(stage=stage,priority=w.tolist(),weak=weak,ranked=log)

def design(history,output,seed):
    rows=defaultdict(list)
    inputs=[]
    for job,events,screen,proof in history:
        spec,source,pool,record=read_calibration(job,events,screen,proof)
        if inputs:
            assert source==common and identity==signature(spec)
        else:
            common=source
            identity=signature(spec)
        inputs.append(record)
        for clip,rs in pool.items():
            rows[clip].extend(rs)
    result=dict(complete=False,method=__doc__,seed=seed,source_jobs=common,
                inputs=inputs,choices={},details={})
    rng=np.random.default_rng(seed)
    for clip,block in spec.items():
        pick,info=proposals(rows[clip],block["stage"],rng,len(inputs),len(block["active_hands"])==2)
        result["choices"][clip]=pick
        result["details"][clip]=info
        best=info["ranked"][0]
        print(clip,info["stage"],best["job"],best["label"],round(best["score"],2),flush=True)
    result["complete"]=True
    with output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)


def signature(spec):
    return {n:(s["stage"],s["source_episodes"],s["measured_sha256"]) for n,s in spec.items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history",nargs=4,type=Path,action="append",required=True,
                         metavar=("JOB","EVENTS","SCREEN","PROOF"))
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("output",type=Path)
    design(**vars(parser.parse_args()))
