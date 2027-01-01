"""Adjust a measured grasp with event-relative wrist and contact corrections.

Apply small, common-frame translations of a loaded wrist pair, clearance along
the grasp axis during disengagement, and local cooked-surface normal corrections.
Fit only the displacement from the prior so that a small edit does not refit
an already working reach. All candidates require native replay and review.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from .prepare_load_relief import bound_delta, measured_events
from .prepare_load_transfer import Transfer, export, pulse, retime
from .prepare_setdown import read, recover
from .reference_diagnostics import RegisteredModel, digest


def route(time, hands, error, spec):
    """Use only *horizontal* terminal error for placement, never object writes."""
    off = np.array(error, dtype=float)
    off[2] = 0.
    off *= min(1., .028/max(np.linalg.norm(off), 1.e-8))
    w = pulse(time,*spec["interval_s"])
    kind = spec["kind"]
    if kind == "reach":
        shift = np.broadcast_to(off*spec["gain"], hands.shape)
    elif kind == "height":
        shift = np.broadcast_to([0.,0.,spec["distance_m"]], hands.shape)
    elif kind == "apart":
        k = np.argmin(abs(time))
        shift = hands[k] - hands[k].mean(0)
        shift[:,2] = 0.
        assert np.linalg.norm(shift,axis=1).min() > .01
        shift = shift/np.linalg.norm(shift,axis=1)[:,None] * spec["distance_m"]
    else:
        raise ValueError(kind)
    return w[:,None,None]*shift


def direct(t, events, names, proximal, duration):
    responses = []
    weight = np.array([1. if "wrist" in n else proximal for n in names[:29]])
    for x in events:
        when = x["time_s"]
        g = np.array(x["jacobian_m_per_rad"])
        outward = g*weight
        detail = (min(.008, x["sdk_depth_m"]-.00165) * outward/
                  (outward@g+.016**2))
        w = pulse(t,when-duration,when-.03,when+.035,when+duration)
        responses.append(w[:,None]*np.clip(detail,-.060,.060))
    return responses


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("probe","spec","cooked","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--case-data",required=True)
    a = p.parse_args()
    spec = read(a.spec)
    b, mf, model, t, Q, O, names, x, drive = recover(a.probe, a.case_data)
    c = model.clip
    d = read(a.probe/"report.json")
    with np.load(a.probe/a.case_data) as z:
        trace = dict(z)
    s = c["contact_release_evidence"]["finger_opening_interval_frames"][0]/30
    q = Q[:,7:36].copy()
    Q[:,7:36] = x
    limits = np.array([model.m.joint(n).range for n in names[:29]])
    waist = spec.get("waist_evidence") or b["pickup_probe"]["arm_reference_banks"][0].get("waist_evidence")
    route_specs = spec["routes"]
    start = min(v["interval_s"][0] for v in route_specs)
    stop = max(v["interval_s"][-1] for v in route_specs)
    opt = Transfer(model, t, Q, O, names, s, dict(begin_s=start-.22, full_s=start,
                   leave_s=stop,finish_s=stop+.22), waist=bool(waist))
    error = O[-1,:3] - np.median(trace["object_pose_wxyz"][-40:,:3],axis=0)
    cooked = dict(path=str(a.cooked.resolve()),sha256=digest(a.cooked))
    cm = RegisteredModel(Path(b["reference_dir"]),dict(c,native_cooked_hand_collision=cooked))
    events = measured_events(cm,trace,d["robot_contact_filter_bodies"])
    events = [v for v in events if v["sdk_depth_m"] > .00298 and v["time_s"]-s <= spec["pressure_until_s"]]
    a.output.mkdir(parents=True,exist_ok=False)
    report = dict(complete=False,source_probe=str(a.probe.resolve()),case=a.case_data,
                  source_probe_sha256=digest(a.probe/"report.json"),spec=spec,events=events,
                  spec_sha256=digest(a.spec),clip=c["clip"],opening_s=s,method=__doc__,
                  endpoint_error_m=error.tolist(),cooked=cooked,batches=[],fits=[])
    directions=[]
    for v in route_specs:
        offset = route(opt.t-s,opt.pos,error,v)
        dx = opt.path(0.,0.,0.,0.,.45,targets=(opt.pos+offset,opt.R),smooth_edit_only=True)
        change = np.zeros_like(x)
        change[np.ix_(opt.index,opt.cols)] = dx
        directions.append(change)
        report["fits"].append(dict(route=v,peak_edit_rad=float(abs(dx).max())))
    axes = np.stack(directions)
    wp = np.array([n.startswith("waist_") for n in names[:29]])
    for group in range(2):
        short = direct(t,events,names,[0.,.025][group],.17)
        long = direct(t,events,names,[0.,.025][group],.43)
        recipes=[]; body=[]; fingers=[]
        size = len(route_specs)+len(events)
        for k,v in enumerate(qmc.Sobol(size+2,scramble=True,seed=607+group).random_base2(5)):
            strength = np.array([a["range"][0]+v[j]*(a["range"][1]-a["range"][0]) for j,a in enumerate(route_specs)])
            delta = np.tensordot(strength,axes,axes=(0,0))
            pressure = v[len(route_specs):size]*1.5-.12
            for f,sm,big in zip(pressure,short,long):
                delta += f*((1.-v[-2])*sm+v[-2]*big)
            change = np.clip(x-q+delta,-.397,.397)
            change[:,wp] = np.clip(change[:,wp],-.156,.156)
            proposal = q+bound_delta(q,change,*limits.T)
            assert abs(np.diff(proposal,axis=0)).max()<.2401
            advance = 0. if group == 0 else (v[-1]-.5)*spec["opening_span_s"]
            body.append(proposal)
            fingers.append(retime(t,drive,s,advance))
            recipes.append(dict(strength=strength.tolist(),pressure=pressure.tolist(),mix=v[-2],advance_s=advance))
        report["batches"].append(export(a.output/f"group{group}",b,mf,c,t,names,np.array(body),fingers,recipes,waist))
    report["complete"]=True
    (a.output/"report.json").write_text(json.dumps(report,indent=2))
    print("ROUTE_UPDATE",c["clip"],"measured peaks",len(events),"axes",len(axes),flush=True)


if __name__=="__main__":
    main()
