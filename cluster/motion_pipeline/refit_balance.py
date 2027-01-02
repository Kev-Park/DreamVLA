"""Re-identify the grasp after the balance of the free robot changes.

Pick the support cue with small measured ankle error and a clear target path.
Use every repeat. Re-fit object-frame hand markers at the new executed poses.
Test the arm and trunk correction alone, with the previous clearance command,
and with the transport path learned from the new stance. No change to reset,
contact geometry or actor. Commands are always scored against the source clock.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .carry_refinement import fade
from .coupled_patch import run_proposals, features, box_step, fit_cubic
from .freeze_commands import content
from .grip_clock import measured_grip
from .reference_diagnostics import RegisteredModel, digest


def select(support, screen, blocks, clip):
    footprint,=[row for row in support["clips"] if row["clip"]==clip]
    obs={r["sha256"]:r for r in footprint["samples"]}
    rank={}
    for b in blocks:
        if b["variant"] in ("replay","incumbent","control"):
            continue
        if len(b["cases"])<2 or not all(r["complete_episode"] for r,e in b["cases"]):
            continue
        scores=[]
        for r,e in b["cases"]:
            k=r["data_sha256"]
            u=obs[k]
            v=screen[k]
            assert u["slot"]==v["slot"]==r["slot"] and u["job"]==v["job"]==b["root"]
            geom=v["geometry"]
            ankle=np.asarray(u["ankles"][2]["error_mm"])
            drift=np.linalg.norm(ankle[:,:2],axis=1).mean()
            intrusion=u["achieved_body"]["peak_mm"]
            body=geom["max_depth_mm"][0]
            early=100*geom["over_depth_samples"]["early"]/geom["samples"]
            view=v["video"]["wrist"]["raw_px"]
            scores.append(drift+.74*intrusion+.28*body+.83*early+.30*view)
        rank[b["variant"]]=float(np.mean(scores))
    return min(rank,key=rank.get),rank


def design(blueprint,support,screen,proof,refs,c,records,manifest,blocks,limits):
    variants={k["variant"]:k for k in blocks}
    assert len(variants)==len(blocks)
    label,ranking=select(support,screen,blocks,c["clip"])
    b=variants[label]
    prev=variants["replay"]
    receipt=b["path"]/"report.json"
    assert digest(receipt)==support["jobs"][b["root"]]==proof["report_sha256"]
    path=Path(json.loads(receipt.read_text())["study"]["command_bank"]["path"])
    assert digest(path)==proof["command_sha256"]
    bank=json.loads(path.read_text())
    case=lambda d:next(s for s in d["clips"] if s["clip"]==c["clip"])
    prior=case(bank)
    frozen=json.loads(blueprint.read_text())
    assert frozen["manifest_sha256"]==bank["manifest_sha256"]==manifest and frozen["complete"]
    alt=case(frozen)
    plan=blueprint.parent/alt["file"]
    assert digest(plan)==alt["sha256"]
    with np.load(plan,allow_pickle=False) as a:
        i=alt["variants"].index("clearance")
        other=a["delta"][i].astype(float)
        other_drive=a["motor"][i].astype(float)
        assert content(other,other_drive,alt["settle_time_s"].get("clearance"))==alt["selection"]["clearance"]["command_sha256"]
        assert content(prev["arms"],prev["hands"],prior["settle_time_s"].get("replay"))==alt["selection"]["replay"]["command_sha256"]
    m=RegisteredModel(refs,c)
    t,q,obj,names=m.load()
    sides=c["active_hands"]
    assert b["names"]==prev["names"]==names
    with np.load(records/(c["clip"]+".npz")) as z:
        record=dict(z)
    timing=measured_grip(records,manifest,c,t,obj)
    assert timing==prior["timing"]==alt["timing"]
    grip=t[timing["closure_frame"]]
    lift=t[timing["first_lift_frame"]]
    finish=t[np.flatnonzero(record["carry"])[-1]]
    end=fade((finish+.40-t)/.65) if finish<t[-1]-.5 else np.ones_like(t)
    on=fade((t-grip+1.26)/.74)
    loaded=fade((t-lift+.04)/.71)
    active=lambda n:any(s in n for s in ("elbow","shoulder","wrist")) and any(n.startswith(s+"_") for s in sides)
    cols=np.array([i for i,n in enumerate(names[:29]) if active(n) or n.startswith("waist_")])
    legs=[i for i,n in enumerate(names[:29]) if any(s in n for s in ("hip_","ankle_","knee_"))]
    ids=np.array([m.m.joint(names[j]).id for j in cols])
    waist=np.array([names[j].startswith("waist_") for j in cols])
    assert len(legs)==12 and sum(waist)==3
    err,J,_,valid=features(m,c,t,names,q,obj,record,b,cols,m.m.jnt_dofadr[ids])
    old,_,_,_=features(m,c,t,names,q,obj,record,prev,cols,m.m.jnt_dofadr[ids])
    # Matched old and new poses share a common hand target. Their difference
    # recovers the achieved grasp; directly fitting all old errors would
    # reproduce its blocked carry. Hand tips and wrist orientation are kept.
    relative=err-old
    w=np.array([.94,.76,.76,.76,1.05,1.05,1.05,.19])
    A=(J*w[None,None,:,None,None]).reshape(len(t),-1,len(cols))
    cap=np.where(waist,.199,.399)
    angles=q[:,cols+7]
    lower,upper=m.m.jnt_range[ids].T
    lo=np.maximum(-cap,lower-angles)
    hi=np.minimum( cap,upper-angles)
    base=b["arms"].astype(float)
    clearance=other-prev["arms"]
    np.testing.assert_allclose(clearance[:,legs],0.,atol=1e-7)
    clearance[:,legs]=0.
    plan_out={}
    meta=dict(clip=c["clip"],stage=prior.get("stage",alt["stage"]),active_hands=sides,
              timing=timing,source=b["root"],source_variant=label,support_ik={},
              source_cases=[r["data_sha256"] for r,e in b["cases"]],ranking=ranking,
              clearance_sha256=digest(blueprint),settle_time_s={},parameters={},
              lost_reach_xyz_mm=(relative[timing["closure_frame"],:,0]*1000).tolist())
    def keep(k,z):
        meta["support_ik"][k]=prior["support_ik"][z]
        if z in prior["settle_time_s"]:
            meta["settle_time_s"][k]=prior["settle_time_s"][z]
        meta["parameters"][k]=None
        plan_out[k]=(variants[z]["arms"],variants[z]["hands"])
    keep("control","control")
    keep("replay","replay")
    keep("stance",label)
    all_lo,all_hi=m.m.jnt_range[[m.m.joint(n).id for n in names[:29]]].T
    caps=np.array([.199 if n.startswith("waist_") else .399 for n in names[:29]])
    def enter(gain,retain,body,clear,carry,lead=.11,bulge=0.):
        # Apply the free arm corridor only outside the acquisition window.
        # Limited component near the palm avoids undoing the new approach.
        gate=1.-on*(1.-loaded)*.84
        a=base+clear*clearance*gate[:,None]
        a=np.clip(a,np.maximum(-caps,all_lo-q[:,7:36]),np.minimum(caps,all_hi-q[:,7:36]))
        a[:,legs]=base[:,legs]
        a[:4]=0.
        # Keep object-facing markers near the loaded contact record after
        # acquisition. Select a mix of measured and demonstrated approach.
        goal=(retain*relative+(1.-retain)*err)
        goal=goal*(1.-loaded[:,None,None,None])+err*loaded[:,None,None,None]*carry
        if bulge:
            goal[:,:,:7,2]+=bulge*(1.-loaded[:,None,None])
        goal[:,:,7]=0.
        x=a[:,cols]
        lower=np.maximum(-.35,np.minimum(lo-x,0.))
        upper=np.minimum(.35,np.maximum(hi-x,0.))
        low=lower*np.where(waist,body,1.)
        high=upper*np.where(waist,body,1.)
        delta=box_step(A,(goal*gain*w[None,None,:,None]).reshape(len(t),-1),
                        low,high,np.where(waist,.111,.082))
        delta=fit_cubic(t,delta*(valid*on*end)[:,None])
        clock=prior["settle_time_s"].get(label)
        grid=t
        if clock is not None:
            u,i=np.unique(clock,return_index=True)
            grid=np.interp(t,u,t[i])
        delta=np.stack([np.interp(grid+lead,t,v) for v in delta.T],axis=1)
        delta*=fade((t-grip+1.66)/.38)[:,None]
        a[:,cols]=np.clip(x+delta,lo,hi)
        assert not a[:4].any() and np.isfinite(a).all() and abs(a).max()<=.4
        assert np.allclose(a[:,legs],base[:,legs],atol=0.)
        assert np.min(a+q[:,7:36]-all_lo)>-.0011 and np.max(a+q[:,7:36]-all_hi)<.0011
        key="refit%02d"%(len(plan_out)-3)
        meta["support_ik"][key]=prior["support_ik"][label]
        if clock is not None:
            meta["settle_time_s"][key]=clock
        meta["parameters"][key]=dict(gain=gain,retain=retain,body=body,clear=clear,carry=carry,
                                           lead=lead,bulge=bulge)
        plan_out[key]=(a,b["hands"])
    for g in (.6,1.02,1.48):
        enter(g,1.,1.,0.,.38)
        enter(g,.68,1.,.83,.52)
        enter(g,.22,.34,1.,.55)
    enter(.91,.7,.92,.37,.53,.23)
    enter(1.2,.66,.92,.41,.60,.07,-.022)
    enter(1.22,.70,.32,.67,.80,.15,.011)
    enter(1.0,.95,.0,.86,.27,.02)
    assert len(plan_out)==16
    return plan_out,names,meta


def main(assets,records,output,history,frozen,support,screen,proof,seed):
    s,a,p=[json.loads(x.read_text()) for x in (support,screen,proof)]
    assert s["complete"] and a["complete"] and a["dense_geometry"] and p["complete"]
    assert len(history)==1 and s["jobs"][history[0][0].name]==a["jobs"][history[0][0].name]["report"]
    index={v["sha256"]:v for v in a["cases"]}
    def propose(*values):
        opt,names,info=design(frozen,s,index,p,*values)
        info["audit_hashes"]={k:digest(v) for k,v in zip(("support","screen","trace"),(support,screen,proof))}
        return opt,names,info
    run_proposals(assets,records,history,output,seed,propose,__doc__,early_ramp=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","records","output"):
        parser.add_argument(k,type=Path)
    for k in ("frozen","support","screen","proof"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--history",action="append",type=Path,nargs=2,required=True)
    main(**vars(parser.parse_args()))
