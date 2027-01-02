"""Check a free arm's wrist route and compensate measured pelvis drift.

The position change is a small, rigid translation of the robot at the
initial reset only. The floor, scene, object trajectory, measured time and
model all stay fixed. Use only after audited arm-only attempts fail. An
unshifted control and the incoming command are always included. For the
unshifted table cases, test localized arm motion without changing stance.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .bounded_refinement import matrices
from .carry_refinement import fade
from .contact_score import load_episode
from .coupled_patch import run_proposals
from .grip_clock import measured_grip
from .loaded_support import displacement, fit_arm, select
from .placement_table import offsets
from .reference_diagnostics import RegisteredModel, digest


def arm_evidence(path, jobs, expected):
    doc = json.loads(path.read_text())
    assert doc["complete"] and doc["dense_geometry"]
    trials = {}
    for job in jobs:
        key = job.name
        report = job/"results/report.json"
        meta = json.loads(report.read_text())
        key_hash = digest(report)
        assert doc["jobs"][key]["report"]==key_hash
        assert meta["complete"] and not meta["body_prescribed"] and not meta.get("initial_placement")
        assert str(meta["command_scope"]).startswith("Arm commands only.")
        assert meta["manifest_sha256"]==expected
        for row in doc["cases"]:
            if row["job"]==key and row["variant"]!="control":
                trials.setdefault(row["clip"],[]).append(dict(
                    job=key, report=key_hash, case=row["sha256"], variant=row["variant"],
                    slot=row["slot"], depth_mm=row["geometry"]["max_depth_mm"][0],
                    task=row["task"], passed=row["all_pass"]))
    return trials


def wrist_leverage(model, b, scores, sides, names, close):
    """Prefer the most effective rotation of an idle wrist at the obstruction."""
    if len(sides)!=1:
        return
    idle, = {"left","right"} - set(sides)
    m = model
    cols = np.array([i for i,n in enumerate(names[:29]) if n.startswith(idle+"_wrist")])
    dofs = m.m.jnt_dofadr[[m.m.joint(names[i]).id for i in cols]]
    samples = []
    for row,_ in b["cases"]:
        z = load_episode(b["path"],row)
        idx = [7+z["joint_names"].tolist().index(v) for v in names]
        for h in scores[row["data_sha256"]]["geometry"]["peak_by_body"]:
            if (h["category"]!="robot_room" or h["time_s"]>=close or
                    not any(v.startswith(idle+"_hand") for v in h["bodies"])):
                continue
            k = int(np.argmin(abs(z["time"]-h["time_s"])))
            m.pose(np.r_[z["qpos"][k,:7],z["qpos"][k,idx]],z["object_pose_wxyz"][k],names)
            ids = {m.m.geom(n).id for n in h["geoms"]}
            hit = min((x for x in m.d.contact if set(x.geom)==ids),key=lambda x:x.dist)
            def jac(g):
                D = np.zeros((3,m.m.nv))
                mj.mj_jac(m.m,m.d,D,None,hit.pos,m.m.geom_bodyid[g])
                return D[:,dofs]
            u,v = map(int,hit.geom)
            j = hit.frame[:3] @ (jac(v)-jac(u))
            samples.append(dict(time=h["time_s"],derivative=j.tolist(),
                          pair=h["bodies"],episode=row["data_sha256"]))
    if not samples:
        return
    gradient = np.median([s["derivative"] for s in samples],axis=0)
    if np.linalg.norm(gradient)<.03:
        return
    return idle,cols,gradient,samples


def propose(review,scores,attempts,refs,c,records,manifest,blocks,limits):
    m = RegisteredModel(refs,c)
    t,q,obj,names = m.load()
    clip,sides = c["clip"],c["active_hands"]
    pool = {v["variant"]:v for v in blocks}
    assert len(pool)==len(blocks) and all(v["names"]==names for v in blocks)
    leader = select(review,clip,pool,scores)
    b = pool[leader]
    doc = json.loads((b["path"]/"report.json").read_text())
    assert not doc.get("initial_placement")
    path = Path(doc["study"]["command_bank"]["path"])
    assert digest(path)==doc["command_bank_sha256"]==review["source_bank_sha256"]
    src, = [v for v in json.loads(path.read_text())["clips"] if v["clip"]==clip]
    timing = measured_grip(records,manifest,c,t,obj)
    assert timing==src["timing"]
    close = t[timing["closure_frame"]]
    hard = m.m.jnt_range[[m.m.joint(n).id for n in names]]
    mask = np.array([any(s in n for s in ("wrist","elbow","shoulder")) for n in names[:29]])
    cols = np.flatnonzero(mask)
    assert len(cols)==14
    lo = np.maximum(-.399, hard[:29,0]-q[:,7:36])
    hi = np.minimum(.399, hard[:29,1]-q[:,7:36])
    with np.load(refs/c["reference"],allow_pickle=False) as z:
        drive = z["finger_joint_positions"]
        assert z["finger_joint_names"].tolist()==names[29:]==limits["names"]
    info = dict(clip=clip,active_hands=sides,timing=timing,source=b["root"],source_variant=leader,
                stage=src["stage"],support_ik={},parameters={},settle_time_s={},initial_xy_m={})
    out = {}
    def add(label,origin,a,xy,details):
        h = pool[origin]["hands"]
        assert np.array_equal(a[:,~mask],pool[origin]["arms"][:,~mask])
        assert not a[:4].any() and not h[:31].any()
        assert np.isfinite(a).all() and np.isfinite(h).all()
        assert np.max(abs(a))<=.400001 and np.max(abs(h))<=.401
        assert (a>=lo-.0011).all() and (a<=hi+.0011).all()
        assert (drive+h>=hard[29:,0]-.00001).all() and (drive+h<=hard[29:,1]+.00001).all()
        info["parameters"][label] = details
        info["initial_xy_m"][label] = [float(v) for v in xy]
        info["support_ik"][label] = src["support_ik"][origin]
        if origin in src["settle_time_s"]:
            info["settle_time_s"][label] = src["settle_time_s"][origin]
        out[label] = a,h
    zero = [0.,0.]
    add("control","control",pool["control"]["arms"],zero,None)
    add("parent",leader,b["arms"],zero,None)
    base = b["arms"].astype(float)
    if src["stage"]=="path":
        hit = wrist_leverage(m,b,scores,sides,names,close)
        if hit is not None:
            idle,wrist,grad,events = hit
            info.update(wrist_events=events,implicated_joints=[names[k] for k in wrist])
            key = int(np.argmax(abs(grad)))
            unit = np.zeros(3)
            unit[key] = np.sign(grad[key])
            joint = names.index(idle+"_shoulder_roll_joint")
            center = np.median([s["time"] for s in events])
            tests = [(k,0.,0.,.92) for k in (.10,.19,.27,.38)] + [
                     (.19,.036,0.,1.05),(.26,.044,0.,1.05),(.34,.058,0.,1.12),
                     (.18,.06,1.,.77),(.29,.068,1.,.91),(.36,.05,1.,1.04),
                     (.25,.024,.5,1.42),(.33,.034,.5,1.43),
                     (.28,0.,1.,1.34),(.34,.08,0.,1.19)]
            for i,(angle,roll,mix,width) in enumerate(tests):
                step = angle*((1.-mix)*unit+mix*grad/np.max(abs(grad)))
                gate = fade((width*1.21-abs(t-center+.04))/(.65*width))*fade((t-.12)/.36)
                a = base.copy()
                a[:,wrist] += gate[:,None]*step
                a[:,joint] += gate * roll * (1. if idle=="left" else -1.)
                a = np.where(abs(a-base)>1.e-7,np.clip(a,lo,hi),base)
                add("test%02d"%i,leader,a,zero,dict(wrist=step.tolist(),roll=roll,width=width))
        else:
            # During a free approach, release unnecessary lateral elbow swing
            # before closing. Do not adjust the learned carry itself.
            lateral = np.array([i for i in cols if any(names[i].startswith(s+"_shoulder") for s in sides)
                                and not "pitch" in names[i]])
            for i in range(14):
                k = (.09,.17,.26,.35,.44,.57,.70)[i%7]
                delay = .57 if i<7 else 1.12
                gate = fade((close-t-delay)/.77)
                a = base.copy()
                a[:,lateral] *= (1.-gate[:,None]*k)
                add("test%02d"%i,leader,a,zero,dict(attenuate=k,delay=delay))
    else:
        assert src["stage"] in ("route","patch") and not src["settle_time_s"]
        trials = attempts[clip]
        assert len(trials)>1 and len({v["job"] for v in trials})>1
        assert not any(v["passed"] for v in trials)
        with np.load(records/(clip+".npz"),allow_pickle=False) as z:
            record = dict(z)
        rows = [v for v in scores.values() if v["clip"]==clip]
        sources,pads,clock,geometry = matrices(m,c,t,q,obj,names,record,b,cols,src,rows)
        close,lift,end = clock
        drift,unit = displacement(t,q,b,lift,end)
        amount = min(.097,np.linalg.norm(drift[:2]))
        info.update(placement_evidence=dict(arm_only=trials,drift_m=drift.tolist(),
                    source_cases=[v["data_sha256"] for v,_ in b["cases"]],
                    fixed_world_target=True,origin_height_unchanged=True,
                    offset_applied="once at initialization",geometry=geometry))
        # Compare no translation with a smaller and a bigger displacement.
        # Compensate for the shifted acquisition point in the arm cue. The
        # world target stays fixed when carrying, even after loss of grip.
        tests = [(0.,0.,.75,.24),(0.,0.,1.,.58),
                 (.27,0.,0.,0.),(.53,0.,0.,0.),(.90,0.,0.,0.),
                 (.27,.74,0.,0.),(.50,.92,0.,0.),(.82,1.,0.,0.),
                 (.39,1.22,.52,.10),(.62,1.12,.54,.20),(.97,1.08,.57,.32),
                 (.56,.67,.80,.42),(.77,.77,.84,.34),(1.,.84,.91,.21)]
        for i,(scale,preserve,carry,wall) in enumerate(tests):
            shift = -unit*amount*scale
            a = base.copy()
            receipt = None
            if preserve or carry or wall:
                gate = fade((t-close+1.53)/1.07)
                if end<t[-1]-.5:
                    gate *= fade((end+1.03-t)/.79)
                a,receipt = fit_arm(t,q,m,cols,names,base,sources,gate[:,None]*shift,
                                     .11,None,clock,preserve,0.,carry,.014,wall,pads)
            add("test%02d"%i,leader,a,shift[:2],dict(scale=scale,preserve=preserve,
                                                       carry=carry,wall=wall,fit=receipt))
    return out,names,info


def main(assets, records, output, history, screen, selection, seed, archive, arms):
    (job,events), = history
    review = json.loads(selection.read_text())
    assert review["job"]==job.name and review["score_sha256"]==digest(job/"audit/scores.json")
    assert review["events_sha256"]==digest(events) and review["screen_sha256"]==digest(screen)
    raw = json.loads(screen.read_text())
    assert raw["complete"] and raw["dense_geometry"]
    rows = {r["sha256"]:r for r in raw["cases"] if r["job"]==job.name}
    doc = json.loads((job/"results/report.json").read_text())
    trials = arm_evidence(archive,arms,doc["manifest_sha256"])
    def recipe(*args):
        return propose(review,rows,trials,*args)
    run_proposals(assets,records,history,output,seed,recipe,__doc__,early_ramp=True)
    offsets(json.loads((output/"bank.json").read_text()),32)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","records","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    for name in ("screen","selection","archive"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",type=Path,nargs="+",required=True)
    parser.add_argument("--seed",type=int,required=True)
    main(**vars(parser.parse_args()))
