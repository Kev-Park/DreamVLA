"""Transfer the parts of measured commands that work across repeated trials.

Keep exact parent and control commands. Prefer a collision-free delivery
over a released object that merely happens to be stationary. For a route
that already transports the prop, vary the stop of the body preview and
the idle arm separately. For an early step, recover a more stationary
stance from the trial history, and test transferring the loaded posture.
All command timing changes leave the physical episode and goals unchanged.
"""
import argparse
from pathlib import Path
import json

import numpy as np

from .carry_refinement import fade
from .coupled_patch import run_proposals
from .execution_refinement import hold_clock
from .freeze_commands import content
from .grip_clock import measured_grip
from .loaded_support import preshift
from .reference_diagnostics import RegisteredModel, digest
from .support_ik import SupportIK, leg_hash


def read(path):
    return json.loads(path.read_text())


def collect(history,screens,soles):
    source = {}
    for job,_ in history:
        p = read(job/"results/report.json")["study"]["command_bank"]
        file = Path(p["path"])
        assert digest(file)==p["sha256"]
        doc = read(file)
        assert doc["complete"] and not doc.get("online")
        source[job.name] = dict(report=digest(job/"results/report.json"),
              audit=digest(job/"audit/scores.json"),bank=p["sha256"],
              spec={v["clip"]:v for v in doc["clips"]})
    def verify(paths,feet):
        result = {}
        for path in paths:
            audit = read(path)
            assert audit["complete"] and (feet or audit["dense_geometry"])
            for job,info in audit["jobs"].items():
                if job not in source:
                    continue
                for key in ("report","bank","audit"):
                    k = "scores" if feet and key=="audit" else key
                    assert info[k]==source[job][key]
            for row in audit["cases"]:
                if row["job"] in source:
                    key = row["job"],row["sha256"]
                    assert key not in result
                    result[key] = row
        return result
    return source,verify(screens,False),verify(soles,True)


def observed(archive,clip,blocks):
    """Rank whole commands by the worse repeat and the typical repeat."""
    source,screens,sole = archive
    result = {}
    for b in blocks:
        key = b["root"],b["variant"]
        p = source[key[0]]["spec"][clip]
        if any(p.get("initial_xy_m",{}).get(key[1],[])):
            continue
        clock = p.get("settle_time_s",{}).get(key[1])
        k = content(b["arms"],b["hands"],clock)
        item = result.setdefault(k,dict(bank=b,spec=p,read=clock,key=k,samples=[]))
        for r,e in b["cases"]:
            idx = key[0],r["data_sha256"]
            g,w = screens[idx],sole[idx]
            assert all(v["slot"]==r["slot"] and v["clip"]==clip and
                       v["variant"]==r["variant"] for v in (e,g,w))
            if not w["loading"]:
                travel = 1.e3
            else:
                travel = np.linalg.norm(np.array(w["loading"]["feet_mm"])[:,:2],axis=1).mean()
            bad = max(g["geometry"]["max_depth_mm"][0],r["maximum_other_depth_mm"])
            excess = max(x["max_joint_excess_rad"] for x in g["continuity"].values())
            pose = g["video"]["wrist"]["raw_px"]+.48*g["video"]["elbow"]["raw_px"]
            jerk = g["continuity"]["arm"]["rms_jerk_rad_s3"]
            free = bad==excess==0.
            loaded = bool(e["full_event"])
            clean = bool(loaded and r["all_pass"] and free)
            reached = bool(loaded and g["transport_before_stability"])
            item["samples"].append(dict(job=key[0],variant=key[1],sha256=idx[1],
                complete=r["complete_episode"],clear=free,strict=clean,transport=reached,
                foot=float(travel),hold=e["longest_event_s"],path=r["carry_joint"],
                penetration=bad,pose=pose,jerk=jerk,limits=excess,
                end=r["end_error_m"],grasp=float(r["grasp_window_contact"]),
                patch=e["mean_patch_recall"],duration=.005*r["carry_samples"]))
    assert all(len(v["samples"])>=2 for v in result.values())
    def rank(case):
        x = case["samples"]
        full = all(p["strict"] for p in x)
        both = all(p["transport"] for p in x)
        # A transferable approach may have an incorrect ending.
        clearance = np.mean([p["clear"] for p in x]) if both else 0.
        scores = [6.*p["path"]+2.*p["grasp"]+1.3*p["patch"]+3.8*min(1.,p["hold"]/p["duration"])
                  +2.5*p["complete"]-min(1.,p["end"]/.10)-.016*p["penetration"]
                  -.006*p["pose"]-.00045*p["jerk"] for p in x]
        if full:
            total = -np.mean([p["pose"]+.023*p["jerk"] for p in x])
        else:
            total = .36*min(scores)+.64*np.mean(scores)
        return full,both,clearance,total
    ranked = sorted(result.values(),key=rank,reverse=True)
    choices = [k for k in ranked if k["bank"]["variant"]!="control"]
    if all(v["transport"] for v in choices[0]["samples"]):
        same = [k for k in choices if all(v["transport"] for v in k["samples"])]
        return choices[0], (same[1:] or choices[1:])[0], "stop"
    def footprint(item):
        return np.mean([p["foot"]+.12*p["penetration"]+.16*p["pose"]-9*p["grasp"]
                        +180.*(not p["complete"]) for p in item["samples"]])
    return choices[0],min(choices[1:],key=footprint),"stance"


def describe(x):
    b = x["bank"]
    return dict(job=b["root"],command=b["variant"],hash=x["key"],cases=x["samples"])


def synthesize(archive,checks,refs,c,records,manifest,blocks,limits):
    model = RegisteredModel(refs,c)
    t,q,obj,names = model.load()
    ik = SupportIK(model,q,obj,names)
    clip = c["clip"]
    sides = c["active_hands"]
    active = np.array([any(s in n for s in ("elbow","shoulder","wrist")) and
                       any(n.startswith(side+"_") for side in sides) for n in names[:29]])
    idle = ~active & np.array([any(s in n for s in ("elbow","shoulder","wrist")) for n in names[:29]])
    torso = np.array([n.startswith("waist_") for n in names[:29]])
    timing = measured_grip(records,manifest,c,t,obj)
    close,lift = (t[timing[k]] for k in ("closure_frame","first_lift_frame"))
    a,b,reason = observed(archive,clip,blocks)
    A,B = a["bank"],b["bank"]
    assert A["names"]==B["names"]==names and a["spec"]["timing"]==b["spec"]["timing"]==timing
    source = A["arms"].astype(float)
    donor = B["arms"].astype(float)
    unit = a["spec"]["support_ik"][A["variant"]]
    alt = b["spec"]["support_ik"][B["variant"]]
    hard = model.m.jnt_range[[model.m.joint(n).id for n in names]]
    caps = np.where(torso,.199,.399)
    lo = np.maximum(-caps,hard[:29,0]-q[:,7:36])
    hi = np.minimum(caps,hard[:29,1]-q[:,7:36])
    with np.load(refs/c["reference"],allow_pickle=False) as z:
        drive = z["finger_joint_positions"]
    out = {}
    header = dict(clip=clip,source=A["root"],source_variant=A["variant"],
            active_hands=sides,timing=timing,parameters={},support_ik={},settle_time_s={},
            stage=a["spec"]["stage"],first=describe(a),second=describe(b),
            selection=reason,audit_sha256=checks)
    def add(label,d,m,cert,clock,params):
        assert np.isfinite(d).all() and np.isfinite(m).all()
        assert not d[:4].any() and not m[:31].any()
        assert abs(d).max()<=.400001 and abs(m).max()<=.401
        assert (d>=lo-.0011).all() and (d<=hi+.0011).all()
        assert (m+drive>=hard[29:,0]-1.e-6).all() and (m+drive<=hard[29:,1]+1.e-6).all()
        assert leg_hash(d[:,ik.cols])==cert["leg_sha256"]
        if clock is not None:
            assert not d[t>=lift-.04][:,ik.cols].any()
            header["settle_time_s"][label] = np.asarray(clock).tolist()
        header["parameters"][label] = params
        header["support_ik"][label] = cert
        out[label] = d,m
    ctrl = next(v for v in blocks if v["root"]==A["root"] and v["variant"]=="control")
    add("control",ctrl["arms"],ctrl["hands"],a["spec"]["support_ik"]["control"],None,None)
    add("parent",source,A["hands"],unit,a["read"],None)
    add("prior",donor,B["hands"],alt,b["read"],None)
    if reason=="stop":
        assert a["read"] is not None
        read = np.array(a["read"])
        fixed = np.flatnonzero(abs(read-read[-1])<1.e-7)
        rest = t[-1]-t[fixed[0]]
        hold = t[-1]-read[-1]
        # Reuse only the inactive arm difference before closure. The active
        # reach, driving target and physical score clock are held fixed.
        arm = idle if not all(x["strict"] for x in a["samples"]) else active
        shape = fade((close+.68-t)/.63)
        tests = [(0.,-.105,0.),(0.,.067,.0),(0.,.146,0.),(0.,.194,.0),
                 (0.,.09,-.040),(0.,.14,.045),(0.,.18,.08),
                 (.28,0.,0.),(.60,0.,0.),(.80,.12,.0),(.4,.154,.055),
                 (-.13,.11,.0),(.22,.107,-.042)]
        for i,(k,delta,phase) in enumerate(tests):
            body = source.copy()
            body[:,arm] += k*shape[:,None]*(donor-source)[:,arm]
            body[:,arm] = np.clip(body[:,arm],lo[:,arm],hi[:,arm])
            stop = min(t[-1]-lift-.8,rest+delta)
            anchor = np.clip(hold+phase,0.,stop-.015)
            clock = hold_clock(t,lift,stop,anchor,1.3)
            add("step%02d"%i,body,A["hands"],unit,clock,dict(arm_mix=k,quiet_s=stop,anchor_s=anchor))
    else:
        assert a["read"] is None and b["read"] is None
        # Blend the virtual displacements, never interpolate the planted
        # feet themselves. Verify the ankle transforms again after the fit.
        ps = preshift(ik,source[:,ik.cols])
        qs = preshift(ik,donor[:,ik.cols])
        ramp = fade((t-close+1.59)/1.10)
        hold = fade((t-lift-.06)/.91)
        # Change balance before the pickup. Test transferring the two
        # forearm poses during the approach, or after both hands take load.
        tests = [(.36,.0,0.),(.68,0.,0.),(1.,0.,0.),(.52,.40,.14),(.54,.85,.56),
                 (.78,.39,.22),(.87,.75,.52),(1.,.54,1.),(1.,.89,.10),
                 (.91,1.2,.56),(.42,.04,1.),(.16,.10,.59),(0.,.0,.44)]
        for i,(balance,reach,raised) in enumerate(tests):
            body = source.copy()
            blend = balance+(reach-balance)*ramp+(raised-reach)*hold
            diff = donor-source
            body[:,active] += blend[:,None]*diff[:,active]
            body[:,torso|idle] += (.82*blend+.18*balance)[:,None]*diff[:,torso|idle]
            changed = torso|active|idle
            body[:,changed] = np.clip(body[:,changed],lo[:,changed],hi[:,changed])
            if balance==1.:
                body[:,ik.cols] = donor[:,ik.cols]
                cert = alt
            elif balance:
                d,cert = ik.solve(balance*(qs-ps),base_shift=ps,reset_frames=4)
                body[:,ik.cols] = d
            else:
                cert = unit
            add("step%02d"%i,body,A["hands"],cert,None,dict(balance=balance,reach=reach,raised=raised))
    return out,names,header


def main(assets,records,output,history,screens,soles,seed):
    bank = collect(history,screens,soles)
    inputs = {str(v):digest(v) for v in screens+soles}
    def propose(*args):
        return synthesize(bank,inputs,*args)
    run_proposals(assets,records,history,output,seed,propose,__doc__,early_ramp=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","records","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    for name in ("screens","soles"):
        parser.add_argument("--"+name,type=Path,nargs="+",required=True)
    parser.add_argument("--seed",type=int,required=True)
    main(**vars(parser.parse_args()))
