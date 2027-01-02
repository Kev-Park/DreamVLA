"""Check for a balance step before fitting another wrist correction.

Only issue ordinary SONIC pose commands. The pelvis is never teleported.
Compare early trunk cues, fixed-ankle leg IK and combinations on the same
grasp. The planned support check and the measured ankle excursions of the
free G1 answer different questions. Neither certifies a pickup.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .carry_refinement import fade
from .contact_score import load_episode
from .coupled_patch import run_proposals
from .execution_refinement import certificate
from .grip_clock import measured_grip
from .reference_diagnostics import RegisteredModel, digest
from .support_ik import SupportIK


def observed(m, block, t, feet, grip):
    """Find first departure of *either* ankle relative to its own reference."""
    doc=json.loads((block["path"]/"report.json").read_text())
    indices=[doc["native_link_names"].index(side+"_ankle_roll_link") for side in m.ankles]
    rows=[]
    for r,e in block["cases"]:
        raw=load_episode(block["path"],r)
        times=raw["time"][raw["native_link_index"]]
        pts=raw["native_link_position"][:,indices]
        y=np.argmin(abs(times[:,None]-t),axis=1)
        good=(times<grip-.25)
        if not good.any():
            continue
        off=pts-feet[y]
        sep=np.linalg.norm(off[:,:,:2],axis=2).max(1)
        over=good & (sep>.021)
        index=np.flatnonzero(np.convolve(over.astype(int),np.ones(3,int),"valid")==3)
        last=good & (times>=times[good][-1]-.31)
        rows.append(dict(slot=r["slot"],sha256=r["data_sha256"],
            departure_s=float(times[index[0]]) if len(index) else None,
            drift_m=np.median(off[last,:,:2].mean(1),axis=0).tolist()))
    assert len(rows)>=2
    drift=np.median([r["drift_m"] for r in rows],axis=0)
    size=np.linalg.norm(drift)
    starts=[r["departure_s"] for r in rows if r["departure_s"] is not None]
    if len(starts)*2<len(rows) or size<.018:
        return rows,None,np.zeros(3)
    return rows,float(np.median(starts)),np.r_[drift/size,0.]


def propose(refs,c,records,manifest,blocks,limits):
    m=RegisteredModel(refs,c)
    t,q,obj,names=m.load()
    timing=measured_grip(records,manifest,c,t,obj)
    grasp=t[timing["closure_frame"]]
    lift=t[timing["first_lift_frame"]]
    src={b["variant"]:b for b in blocks}
    assert len(src)==len(blocks)
    base=src["replay"]
    cmd=base["arms"].astype(float)
    doc=json.loads((base["path"]/"report.json").read_text())
    p=Path(doc["study"]["command_bank"]["path"])
    assert digest(p)==doc["command_bank_sha256"]
    prior,=[z for z in json.loads(p.read_text())["clips"] if z["clip"]==c["clip"]]
    solver=SupportIK(m,q,obj,names)
    evidence,step,direction=observed(m,base,t,solver.feet@m.R.T+m.t,grasp)
    header=dict(clip=c["clip"],source=base["root"],source_variant=base["variant"],
                support_ik={},parameters={},settle_time_s={},active_hands=c["active_hands"],
                timing=timing,evidence=evidence,departure_s=step,direction=direction.tolist())
    origin=cmd[:,solver.cols]
    # Never overlap two leg plans. An early cue must return to the unmodified
    # pose before any previous support adjustment or change to the body clock.
    nonzero=np.flatnonzero(np.max(np.abs(origin),axis=1)>1e-8)
    finish=min(grasp-.60,t[nonzero[0]]-.15 if len(nonzero) else np.inf)
    lead=step if step is not None else grasp*.48
    start=max(.105,lead-1.02)
    assert start+.51<finish
    early=fade((t-start)/min(.59,.49*(finish-start)))
    early*=fade((finish-t)/min(.68,.49*(finish-start)))
    short=early*fade((lead+1.03-t)/.57)
    waist=names.index("waist_pitch_joint")
    trim=[j for j,n in enumerate(names[:29]) if "shoulder_pitch" in n]
    low,high=m.m.jnt_range[[m.m.joint(n).id for n in names[:29]]].T
    caps=np.array([.199 if n.startswith("waist_") else .399 for n in names[:29]])
    lo,hi=np.maximum(-caps,low-q[:,7:36]),np.minimum(caps,high-q[:,7:36])
    result={}
    def save(label,b,a,proof,params):
        v=b["variant"]
        assert not a[:4].any() and not b["hands"][:31].any()
        assert abs(a).max()<=.4 and abs(b["hands"]).max()<=.401
        assert (a>=lo-.0011).all() and (a<=hi+.0011).all()
        if v in prior["settle_time_s"]:
            assert not a[t>=lift-.05,:][:,solver.cols].any()
            header["settle_time_s"][label]=prior["settle_time_s"][v]
        header["parameters"][label]=params
        header["support_ik"][label]=proof
        result[label]=(a,b["hands"])
    for v in ("control","incumbent","replay"):
        save(v,src[v],src[v]["arms"],certificate(c["clip"],src[v],solver.cols),None)

    # Recover the previously certified displacement from ankle kinematics.
    # Keep both plans disjoint and re-verify the combined command.
    measured,_,_=solver.fk(origin[:,solver.order].reshape(-1,6))
    prior_shift=(solver.P-measured).reshape(-1,2,3).mean(1)@m.R.T
    solver.verify(origin,prior_shift)
    for j,(tilt,travel,dip,swing,brief) in enumerate((
        (-.10,0.,0.,0.,True),(-.19,0.,0.,0.,False),(.12,0.,0.,0.,False),
        (0.,0.,0.,.24,False),(-.11,0.,0.,.25,False),
        (0.,-.045,-.012,0.,True),(0.,-.09,-.031,0.,False),
        (0.,.06,-.024,0.,False),(0.,0.,-.045,0.,False),
        (-.115,-.055,-.018,0.,False),(.12,-.072,-.026,0.,False),
        (-.13,.055,-.02,0.,False),(-.115,-.062,-.02,.24,True))):
        curve=short if brief else early
        shift=curve[:,None]*(travel*direction+np.array([0.,0.,dip]))
        delta,check=solver.solve(shift,reset_frames=4)
        assert not ((abs(origin).max(1)>1e-8)&(abs(delta).max(1)>1e-8)).any()
        a=cmd.copy()
        a[:,waist]=np.clip(a[:,waist]+curve*tilt,lo[:,waist],hi[:,waist])
        a[:,trim]=np.clip(a[:,trim]+curve[:,None]*swing,lo[:,trim],hi[:,trim])
        a[:,solver.cols]+=delta
        frame=prior_shift+check["scale"]*shift
        proof=solver.verify(a[:,solver.cols],frame)
        proof.update(reset_frames=4,early_plan=check,previous=header["support_ik"]["replay"])
        name="balance%02d"%j
        save(name,base,a,proof,dict(tilt_rad=tilt,travel_m=travel,dip_m=dip,swing_rad=swing,
                     short=brief,begin_s=start,latest_return_s=finish))
    return result,names,header


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("assets","records","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    parser.add_argument("--seed",type=int,required=True)
    run_proposals(**vars(parser.parse_args()),proposal=propose,method=__doc__,early_ramp=True)
