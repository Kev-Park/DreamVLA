"""Localize the next change to the smallest implicated part of the trajectory.

Compare the same recorded cue with alternatives. During a successful
reach, look for an unnecessary approach detour or a digit of the other
hand touching a nearby surface. During an obstructed lift, separate
saturated postures from commanded support. In bimanual holds, compare
load-pad curl with keeping the acquisition span. Work from real free
rollouts. Never attach a payload or overwrite any measured target.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .carry_refinement import fade
from .contact_score import load_episode
from .coupled_patch import run_proposals
from .finger_command_study import fingers
from .grip_clock import measured_grip
from .loaded_support import select
from .reference_diagnostics import RegisteredModel, digest


def passive(m,t,b,screens,names,sides,close):
    """Use signed Jacobians at measured idle-digit contacts.

    Keep the arm pose command exactly equal. Estimate one local direction
    per colliding digit across repeated observations. A grazing corner can
    have a small first derivative. Compare several bounded steps.
    """
    if len(sides)!=1:
        return None
    idle, = {"right","left"} - set(sides)
    cols = m.m.jnt_dofadr[[m.m.joint(n).id for n in names[29:]]]
    samples = []
    for r,_ in b["cases"]:
        z = load_episode(b["path"],r)
        order = [7+z["joint_names"].tolist().index(n) for n in names]
        for issue in screens[r["data_sha256"]]["geometry"]["peak_by_body"]:
            if not any(v.startswith(idle+"_hand_") for v in issue["bodies"]):
                continue
            when = issue["time_s"]
            if when>=close-.15 or when<=1.05:
                continue
            ix = int(np.argmin(abs(z["time"]-when)))
            m.pose(np.r_[z["qpos"][ix,:7],z["qpos"][ix,order]],z["object_pose_wxyz"][ix],names)
            pair = {m.m.geom(n).id for n in issue["geoms"]}
            hit = min((h for h in m.d.contact if set(h.geom)==pair),key=lambda v:v.dist)
            def jac(g):
                D = np.zeros((3,m.m.nv))
                mj.mj_jac(m.m,m.d,D,None,hit.pos,m.m.geom_bodyid[g])
                return D[:,cols]
            u,v = map(int,hit.geom)
            normal = hit.frame[:3]@(jac(v)-jac(u))
            normal[[not n.startswith(idle+"_") for n in names[29:]]] = 0.
            if np.max(abs(normal)) < .001:
                continue
            samples.append(dict(when=when,names=issue["bodies"],depth_mm=-hit.dist*1000,
                                unit_step=(normal/np.max(abs(normal))).tolist(),
                                case=r["data_sha256"]))
    if not samples:
        return None
    when = np.array([v["when"] for v in samples])
    D = np.array([v["unit_step"] for v in samples])
    direction = D.sum(0)/np.maximum(1.,(abs(D)>1.e-6).sum(0))
    thumb = np.array(["thumb" in n for n in names[29:]])
    def change(amount, opposing, width):
        gate = fade((t-when.min()+width)/(.69*width))*fade((when.max()+width-t)/(.73*width))
        gate[:31] = 0.
        return gate[:,None]*direction*np.where(thumb,opposing,amount)
    return samples, change


def propose(review, scores, refs, c, records, manifest, blocks, limits):
    model = RegisteredModel(refs,c)
    t,q,obj,names = model.load()
    clip, sides = c["clip"],c["active_hands"]
    pool = {b["variant"]:b for b in blocks}
    assert len(pool)==len(blocks) and all(v["names"]==names for v in blocks)
    leader = select(review,clip,pool,scores)
    # If both the incumbent and an alternative pass every calibration
    # repeat, keep the incumbent as the geometrically known comparison.
    if review["clips"][clip]["ranking"]["parent"]["eligible"]:
        leader = "parent"
    b = pool[leader]
    doc = json.loads((b["path"]/"report.json").read_text())
    path = Path(doc["study"]["command_bank"]["path"])
    assert digest(path)==doc["command_bank_sha256"]==review["source_bank_sha256"]
    parent, = [v for v in json.loads(path.read_text())["clips"] if v["clip"]==clip]
    timing = measured_grip(records,manifest,c,t,obj)
    assert timing==parent["timing"]
    with np.load(records/(clip+".npz"),allow_pickle=False) as z:
        record = dict(z)
    with np.load(refs/c["reference"],allow_pickle=False) as z:
        drive = z["finger_joint_positions"].astype(float)
        assert z["finger_joint_names"].tolist()==names[29:]==limits["names"]
    active = np.array([any(n.startswith(side+"_") for side in sides) for n in names[29:]])
    close = t[timing["closure_frame"]]
    lift = t[timing["first_lift_frame"]]
    last = t[np.flatnonzero(record["carry"])[-1]]
    source = b["arms"].astype(float)
    motor = b["hands"].astype(float)
    lower,upper = (np.array(limits[k]) for k in ("lower","upper"))
    hard = model.m.jnt_range[[model.m.joint(n).id for n in names]]
    torso = np.array([v.startswith("waist_") for v in names[:29]])
    arms = np.array([any(k in v for k in ("shoulder","elbow","wrist")) for v in names[:29]])
    assert arms.sum()==14 and torso.sum()==3
    caps = np.where(torso,.199,.399)
    lo = np.maximum(-caps,hard[:29,0]-q[:,7:36])
    hi = np.minimum(caps,hard[:29,1]-q[:,7:36])
    header = dict(clip=clip,source=b["root"],source_variant=leader,active_hands=sides,
                  timing=timing,stage=parent["stage"],parameters={},settle_time_s={},
                  support_ik={},cases=[r["data_sha256"] for r,_ in b["cases"]])
    out = {}
    def save(label,origin,a,h,info):
        assert not a[:4].any() and not h[:31].any()
        assert np.isfinite(a).all() and np.isfinite(h).all()
        assert np.array_equal(a[:,~(arms|torso)],pool[origin]["arms"][:,~(arms|torso)])
        assert abs(a).max()<=.40001 and abs(a[:,torso]).max()<=.2
        assert (a>=lo-.0011).all() and (a<=hi+.0011).all()
        assert abs(h).max()<=.401
        assert (drive+h>=hard[29:,0]-1.e-6).all() and (drive+h<=hard[29:,1]+1.e-6).all()
        header["support_ik"][label] = parent["support_ik"][origin]
        if origin in parent["settle_time_s"]:
            header["settle_time_s"][label] = parent["settle_time_s"][origin]
        header["parameters"][label] = info
        out[label] = a,h
    def vary(i,params,a=None,extra=None):
        h = motor.copy()
        if extra is not None:
            update = np.clip(drive+np.clip(motor+extra,-.399,.399),lower,upper)-drive
            h = np.where(abs(extra)>1.e-7,update,motor)
        if a is None:
            a = source
        a = np.where(abs(a-source)>1.e-7,np.clip(a,lo,hi),source)
        params.update(arm_delta=float(np.max(abs(a-source))),digit_delta=float(np.max(abs(h-motor))))
        save("local%02d"%i,leader,a,h,params)

    save("control","control",pool["control"]["arms"],pool["control"]["hands"],None)
    save("parent",leader,source,motor,None)
    defect = passive(model,t,b,scores,names,sides,close)
    if defect:
        samples,change = defect
        header.update(reason="idle-digit contact",contacts=samples)
        for i,(bend,thumb,width) in enumerate((
                (.075,0.,.8),(.14,0.,.8),(.22,0.,.8),(.28,0.,.8),
                (.075,.08,.8),(.14,.08,.8),(.22,.08,.8),(.28,.08,.8),
                (.18,.13,1.2),(.24,.12,1.1),(.165,.043,.57),(.23,.04,.58),
                (.125,.055,1.2),(.27,.155,.99))):
            extra = change(bend,thumb,width)
            assert not extra[:,active].any()
            vary(i,dict(bend=bend,thumb=thumb,width=width),extra=extra)
    elif header["stage"]=="path":
        header.update(reason="approach fidelity")
        for i,(strength,lead,scope) in enumerate(
                [(s,.64,"arm") for s in (.05,.11,.18,.27,.36,.46)]
                +[(s,.55,"all") for s in (.07,.17,.33,.52)]
                +[(s,1.24,"arm") for s in (.12,.20,.34,.48)]):
            alpha = strength*fade((close-t-lead)/.78)
            a = source.copy()
            mask = arms if scope=="arm" else arms|torso
            a[:,mask] *= 1.-alpha[:,None]
            vary(i,dict(strength=strength,lead=lead,scope=scope),a)
    elif header["stage"]=="route":
        # Preserve the reach that already establishes load. Test unwinding
        # the late, sometimes saturated correction rather than adding more.
        # Positive flexion of shoulder pitch moves the hand back on this
        # chain. Reaching in front may make space for the payload at rise.
        header.update(reason="congested carry")
        arm = np.array([any(v.startswith(side+"_") for side in sides)
                        for v in names[:29]]) & arms
        pitch = np.array(["shoulder_pitch" in v for v in names[:29]]) & arm
        trials = [(.34,.0,-.13),(.34,.0,-.24),(.34,.0,-.36),(.34,.0,-.55),
                  (.34,.28,0.),(.34,.55,0.),(.34,.85,0.),(.34,1.,0.),
                  (.08,.54,-.12),(.69,.54,-.12),(.12,.78,-.18),
                  (.43,.46,-.33),(.04,.95,-.345),(.64,.72,-.31)]
        for i,(delay,unwind,advance) in enumerate(trials):
            phase = fade((t-lift-delay)/.60)
            a = source.copy()
            a[:,arm] *= 1.-unwind*phase[:,None]
            a[:,torso] *= 1.-.6*unwind*phase[:,None]
            a[:,pitch] += advance*phase[:,None]
            vary(i,dict(delay=delay,unwind=unwind,advance=advance),a)
    else:
        # Find the side whose distal contact is missing first. Test
        # curling those pads separately from changing whole-arm span.
        assert header["stage"]=="patch" and len(sides)==2
        header.update(reason="bilateral grip")
        ids = [[record["body_names"].tolist().index(s+"_hand_"+p+"_link")
                for p in ("thumb_2","index_1","middle_1")] for s in ["left","right"]]
        window = (t>close-.1)&(t<=lift+.5)
        wanted = record["contact_mask"][window][:,ids].mean(0)
        observed = []
        for row,_ in b["cases"]:
            z = load_episode(b["path"],row)
            start = (z["time"]>close-.1)&(z["time"]<=lift+.5)
            take = [doc["contact_filter_bodies"].index(v) for v in record["body_names"]]
            observed.append((np.linalg.norm(z["object_hand_force"][start][:,take],axis=-1)[:,ids]>.1).mean(0))
        error = np.maximum(0.,wanted-np.mean(observed,0))
        problem = np.argmax(error.sum(1))
        header["pad_duty"] = dict(wanted=wanted.tolist(),actual=np.mean(observed,0).tolist(),
                                  focus=["left","right"][int(problem)])
        phase = fade((t-close+.22)/.31)*fade((last+.18-t)/.50)
        lead = np.zeros((2,3))
        lead[problem] = 1.
        cue = .25+.75*error/np.maximum(.1,error.max())
        roll = [names.index(s+"_shoulder_roll_joint") for s in ("left","right")]
        tests = [(.18,0.,0.),(.32,0.,0.),(-.13,0.,0.),(0.,.18,0.),(0.,.32,0.),
                 (.16,.13,0.),(.08,.21,.04),(.18,.13,.075),(.25,.0,.12),
                 (.0,.22,.14),(.20,.23,.03),(.30,-.12,.04),(.08,.19,-.05),(.0,.0,.11)]
        for i,(both,one,travel) in enumerate(tests):
            change = phase[:,None]*(both*cue+one*lead).ravel()
            extra = fingers(change,t,sides,names[29:])
            a = source.copy()
            gate = fade((t-close+.23)/.34)*fade((last+.2-t)/.61)
            a[:,roll] += gate[:,None]*np.array([-travel,travel])
            vary(i,dict(both=both,one=one,travel=travel),a,extra)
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
