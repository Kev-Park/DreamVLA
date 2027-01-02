"""Separate tracking error in the base from occlusion of a pickup path.

This is a geometric diagnostic on recorded states only. Test the *original*
object path against the demonstrated lower body, the recorded lower body
and the latter translated by its measured horizontal root error. The last
test is counterfactual. None of these substitutions run in the simulator,
modify a trace, or give a pickup any additional credit.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .contact_score import load_episode
from .grip_clock import measured_grip
from .paired_refinement import load
from .reference_diagnostics import RegisteredModel, digest


def box(m, q, target, names):
    """Overlaps excluding arms, hands and shoulders, in millimetres."""
    m.pose(q, target, names)
    result = 0.
    worst = None
    for contact in m.d.contact:
        if contact.dist >= 0.:
            continue
        i, j = map(int, contact.geom)
        if m.kinds[j] == "object":
            i, j = j, i
        if m.kinds[i] != "object" or m.kinds[j] != "robot" or not (m.enabled(i) and m.enabled(j)):
            continue
        part = m.m.body(m.m.geom_bodyid[j]).name
        if not any(key in part for key in ("hip_", "knee_", "ankle_", "waist_", "pelvis", "torso")):
            continue
        depth = -1000.*float(contact.dist)
        if depth > result:
            result, worst = depth, part
    return result, worst


def describe(arr):
    return dict(fraction_over_mm=float(np.mean(arr >= 1.)),
                peak_mm=float(np.max(arr)), samples=len(arr))


def analyze(args):
    jobs, contacts, c, refs, manifest, variants = args
    m = RegisteredModel(refs,c)
    t, q, obj, names = m.load()
    with np.load(contacts/(c["clip"]+".npz")) as a:
        carry = a["carry"].astype(bool)
        np.testing.assert_allclose(a["target_object_pose"],obj,atol=1e-6)
    timing = measured_grip(contacts,manifest,c,t,obj)
    ankles = list(m.ankles.values())
    ref = []
    for k in range(len(t)):
        depth,_ = box(m,q[k],obj[k],names)
        ref.append([depth,*((m.d.xpos[ankles]@m.R.T+m.t).reshape(-1))])
    ref = np.array(ref)
    goal = np.flatnonzero(carry)[::3]
    onset = goal[0]
    feet = ref[:,1:].reshape(-1,2,3)
    result = dict(clip=c["clip"],reference_sha256=c["reference_sha256"],
                  contact_sha256=digest(contacts/(c["clip"]+".npz")),
                  reference=describe(ref[goal,0]), samples=[])
    for job in jobs:
        raw, audit, doc, _, bank, path = load(job)
        assert manifest == doc["manifest_sha256"] and not doc["body_prescribed"]
        spec, = [s for s in bank["clips"] if s["clip"]==c["clip"]]
        assert spec["timing"] == timing and timing["first_lift_frame"] == onset
        indices = [doc["native_link_names"].index(side+"_ankle_roll_link") for side in m.ankles]
        for r in audit["rows"]:
            if r["clip"]!=c["clip"] or r["variant"] not in variants:
                continue
            z = load_episode(raw,r)
            order = [z["joint_names"].tolist().index(n)+7 for n in names]
            include = goal[t[goal]<=z["time"][-1]+.006]
            out = dict(job=job.name,variant=r["variant"],slot=r["slot"],sha256=r["data_sha256"],
                       complete=r["complete_episode"],coverage=len(include)/len(goal))
            result["samples"].append(out)
            if not len(include):
                continue
            time = z["time"]
            idx = np.argmin(abs(t[include,None]-time),axis=1)
            tracked = np.c_[z["qpos"][idx,:7],z["qpos"][idx][:,order]]
            error = tracked[:,:3] - q[include,:3]
            axes = 1000*error
            out["pelvis_median_mm"] = np.median(axes,axis=0).tolist()
            out["pelvis_finish_mm"] = axes[-1].tolist()
            fixes = tracked.copy()
            fixes[:,:2] -= error[:,:2]
            frozen, corrected, bodies = [], [], []
            for k,u,v in zip(include,tracked,fixes):
                d,part = box(m,u,obj[k],names)
                frozen.append(d)
                bodies.append(part)
                corrected.append(box(m,v,obj[k],names)[0])
            out.update(achieved_body=describe(np.array(frozen)), aligned_body=describe(np.array(corrected)),
                       worst=bodies[int(np.argmax(frozen))], peak_s=float(t[include[np.argmax(frozen)]]))
            # The measured feet are independent link readbacks, without
            # reconstructing the tracker state from command targets.
            p = z["native_link_position"][:,indices]
            ix = time[z["native_link_index"]]
            out["ankles"] = []
            for stamp in (1.,2.,float(t[onset]),float(t[include[-1]])):
                b = np.argmin(abs(ix-stamp))
                h = np.argmin(abs(t-ix[b]))
                out["ankles"].append(dict(time_s=float(ix[b]), actual_delta_mm=((p[b]-p[0])*1e3).tolist(),
                         target_delta_mm=((feet[h]-feet[0])*1e3).tolist(),
                         error_mm=((p[b]-feet[h])*1e3).tolist()))
    return result


def run(jobs, contacts, output, variants, workers):
    assert len(set(jobs)) == len(jobs) and len(set(variants)) == len(variants)
    _, _, doc, ref, _, _ = load(jobs[0])
    manifest = doc["manifest_sha256"]
    work = [(jobs,contacts,c,ref,manifest,variants) for c in
            json.loads((ref/"manifest.json").read_text())["clips"]]
    article = dict(method=__doc__, source_manifest=manifest, rate_hz=10,
                   jobs={j.name:digest(j/"results/report.json") for j in jobs},
                   variants=variants, clips=[])
    output.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for item in pool.map(analyze,work):
            assert item["samples"]
            article["clips"].append(item)
            print(item["clip"],len(item["samples"]),flush=True)
    article["complete"] = True
    (output/"support.json").write_text(json.dumps(article,indent=2,allow_nan=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contacts",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("jobs",nargs="+",type=Path)
    parser.add_argument("--variants",nargs="+",required=True)
    parser.add_argument("--workers",type=int,required=True)
    run(**vars(parser.parse_args()))
