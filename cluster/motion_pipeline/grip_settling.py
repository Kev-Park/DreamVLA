"""Estimate late digit-pressure changes from repeated free-body rollouts.

Use measured terminal slip to break ties between unobstructed carry paths.
Apply small, smooth differential changes in existing digit motor channels.
An early release or a body obstruction requires a separate experiment.
No re-timing, changes in the policy, or measurement feedback at execution.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .carry_refinement import fade
from .contact_score import load_episode
from .coupled_patch import run_proposals
from .finger_command_study import fingers
from .grip_clock import measured_grip
from .loaded_support import select
from .reference_diagnostics import RegisteredModel, digest


def tail_error(z):
    """Dimensionless peak-to-limit ratios over the unchanged scoring window."""
    t = z["time"]
    tail = t >= t[-1] - .4
    pose = z["object_pose_wxyz"][tail]
    if len(pose) < 76:
        return [1.e3]*3
    loc = pose[:,:3].astype(float)
    rot = Rotation.from_quat(pose[:,[4,5,6,3]])
    step = np.diff(t[tail].astype(float))
    return [float(max(np.linalg.norm(np.diff(loc,axis=0),axis=1)/step)/.05),
            float(max((rot[:-1].inv()*rot[1:]).magnitude()/step)/.25),
            float(max(np.linalg.norm(loc-loc[0],axis=1))/.01)]


def choose(review,clip,pool,scores):
    ranks = review["clips"][clip]["ranking"]
    evidence = {}
    for key,v in ranks.items():
        if key == "control" or not v["full"]:
            continue
        # Enforce the approach and overlap conditions on *every* paired slot.
        if any(w["approach_mm"] < 2 or w["largest_overlap_mm"] > 0 for w in v["trials"]):
            continue
        b = pool[key]
        if not all(r["complete_episode"] and r["end_mechanism"]
                   and r["carry_joint"]>.80 and r["end_error_m"]<.05 for r,_ in b["cases"]):
            continue
        evidence[key] = [tail_error(load_episode(b["path"],r)) for r,_ in b["cases"]]
    if not evidence:
        return select(review,clip,pool,scores), evidence
    return max(evidence,key=lambda k:(ranks[k]["eligible"],ranks[k]["full"],
               -np.max(evidence[k]),ranks[k]["rank_score"],k)), evidence


def propose(review,scores,refs,c,records,manifest,blocks,limits):
    model = RegisteredModel(refs,c)
    t,_,obj,names = model.load()
    clip,sides = c["clip"],c["active_hands"]
    pool = {b["variant"]:b for b in blocks}
    assert len(pool)==len(blocks) and all(v["names"]==names for v in blocks)
    leader,evidence = choose(review,clip,pool,scores)
    b = pool[leader]
    doc = json.loads((b["path"]/"report.json").read_text())
    path = Path(doc["study"]["command_bank"]["path"])
    assert digest(path)==doc["command_bank_sha256"]==review["source_bank_sha256"]
    parent, = [v for v in json.loads(path.read_text())["clips"] if v["clip"]==clip]
    timing = measured_grip(records,manifest,c,t,obj)
    assert timing==parent["timing"]
    with np.load(records/(clip+".npz"),allow_pickle=False) as z:
        last = t[np.flatnonzero(z["carry"])[-1]]
    with np.load(refs/c["reference"],allow_pickle=False) as z:
        drive = z["finger_joint_positions"].astype(float)
        assert z["finger_joint_names"].tolist()==names[29:]==limits["names"]
    close,lift = [t[timing[k]] for k in ("closure_frame","first_lift_frame")]
    motor = b["hands"].astype(float)
    lower,upper = (np.array(limits[k]) for k in ("lower","upper"))
    hard = model.m.jnt_range[[model.m.joint(n).id for n in names[29:]]]
    header = dict(clip=clip,source=b["root"],source_variant=leader,active_hands=sides,
                  timing=timing,stage=parent["stage"],parameters={},settle_time_s={},
                  support_ik={},cases=[r["data_sha256"] for r,_ in b["cases"]],
                  velocity_spin_drift_ratios=evidence,screen_sha256=review["screen_sha256"])
    out = {}
    def save(label,origin,h,info):
        assert not h[:31].any() and abs(h).max()<=.401
        assert (drive+h>=hard[:,0]-1.e-6).all() and (drive+h<=hard[:,1]+1.e-6).all()
        header["support_ik"][label] = parent["support_ik"][origin]
        if origin in parent["settle_time_s"]:
            header["settle_time_s"][label] = parent["settle_time_s"][origin]
        header["parameters"][label] = info
        out[label] = pool[origin]["arms"],h

    save("control","control",pool["control"]["hands"],None)
    save("parent",leader,b["hands"],None)
    # Keep the initial grasp untouched on complete carries. On a failed
    # approach use the beginning of the contact patch as a diagnostic.
    held = min(e["longest_event_s"] for _,e in b["cases"])
    if evidence:
        start,width = max(lift+.19,t[-1]-1.40),.52
    elif held>=.5:
        start,width = lift+.08,.33
    else:
        start,width = close-.25,.29
    ramp = fade((t-start)/width)
    if last<t[-1]-.55:
        ramp *= fade((last+.17-t)/.36)
    header.update(start_s=float(start),width_s=width,min_event_s=held)
    # Independent thumb/index and middle cues, then redistribution
    # between finger pairs. The inactive hand never changes.
    scale = 1. if evidence else 1.65
    trial = [(s,s,0.) for s in (.025,-.025,.061,-.061,.111,-.111)]
    trial += [(0.,0.,s) for s in (.056,.128,-.064)]
    trial += [(.056,0.,.07),(0.,.056,.07),(-.04,-.04,.11),
              (-.08,.032,0.),(.032,-.08,.04)]
    trial += [(d,-d,.7*d) for d in np.linspace(-.119,.119,16)]
    baseline = drive+motor
    seen = {motor.astype(np.float32).tobytes()}
    for i,knobs in enumerate(trial):
        if len(out)==16:
            break
        change = ramp[:,None]*np.tile(np.array(knobs)*scale,2)
        extra = fingers(change,t,sides,names[29:])
        # Respect each channel's remaining margin. A pre-existing saturated
        # target never snaps to another limit as a side effect of a ramp.
        update = np.clip(motor+extra,np.minimum(motor,-.399),np.maximum(motor,.399))
        h = np.clip(drive+update,np.minimum(lower,baseline),np.maximum(upper,baseline))-drive
        h = np.where(abs(extra)>1.e-8,h,motor)
        identity = h.astype(np.float32).tobytes()
        if identity in seen:
            continue
        seen.add(identity)
        save("grip%02d"%i,leader,h,dict(thumb_index_middle_rad=(np.array(knobs)*scale).tolist(),
            max_actual_rad=float(abs(h-motor).max())))
    assert len(out)==16, "saturated command, use a different contact basis"
    return out,names,header

def main(assets,records,output,history,screen,selection,seed):
    assert len(history)==1
    job, events = history[0]
    review = json.loads(selection.read_text())
    assert review["job"]==job.name
    assert review["score_sha256"]==digest(job/"audit/scores.json")
    assert review["events_sha256"]==digest(events) and review["screen_sha256"]==digest(screen)
    doc = json.loads(screen.read_text())
    assert doc["complete"] and doc["dense_geometry"]
    rows = {r["sha256"]:r for r in doc["cases"] if r["job"]==job.name}
    def recipe(*args):
        return propose(review,rows,*args)
    run_proposals(assets,records,history,output,seed,recipe,__doc__,early_ramp=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("assets","records","output"):
        parser.add_argument(k,type=Path)
    parser.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    parser.add_argument("--screen",type=Path,required=True)
    parser.add_argument("--selection",type=Path,required=True)
    parser.add_argument("--seed",type=int,required=True)
    main(**vars(parser.parse_args()))
