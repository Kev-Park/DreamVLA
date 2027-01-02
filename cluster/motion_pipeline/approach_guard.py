"""Turn a measured early approach error into a bounded pre-grasp margin.

For each active fingertip, estimate how far the freely tracking robot moves
towards the object beyond its reference. Use the original object position,
never transport a dropped object back into the plan. Cap the estimate at the
first actual displacement; tracking after a hit is confounded by the hit.
"""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .contact_score import load_episode
from .reference_diagnostics import digest


def margin(results, model, times, q, obj, names, arrival):
    results = Path(results)
    doc = json.loads((results/"report.json").read_text())
    assert doc["complete"] and not doc["body_prescribed"]
    assert doc["manifest_sha256"]==digest(model.references/"manifest.json")
    clip = model.clip
    indices = [model.m.body(s+"_hand_"+d+"_link").id for s in clip["active_hands"]
               for d in ("thumb_2","index_1","middle_1")]
    def position(qi,oi):
        model.pose(qi,oi,names,collisions=False)
        return model.d.xpos[indices]@model.R.T+model.t
    target = np.array([position(q[i],obj[i]) for i in range(arrival+1)])
    axis = obj[:arrival+1,None,:3]-target
    axis /= np.maximum(.03,np.linalg.norm(axis,axis=2,keepdims=True))
    errors, drift, sources = [],[],[]
    for row in doc["cases"]:
        if row["clip"]!=clip["clip"] or row["variant"]!="control" or row["checkpoint"]!="4999":continue
        assert row["reference_sha256"]==clip["reference_sha256"]
        z = load_episode(results,row)
        ti = z["time"]
        if ti[-1]<times[arrival]:
            continue
        k = np.searchsorted(ti,times[:arrival+1]-1.e-6)
        order = [z["joint_names"].tolist().index(n)+7 for n in names]
        states = np.c_[z["qpos"][k,:7],z["qpos"][k][:,order]]
        poses = z["object_pose_wxyz"][k]
        observed = np.array([position(qi,oi) for qi,oi in zip(states,poses)])
        into = ((observed-target)*axis).sum(2).max(1)
        moved = np.flatnonzero(np.linalg.norm(poses[:,:3]-obj[:arrival+1,:3],axis=1)>.008)
        if moved.size:
            end = int(moved[0])
            into[end:] = np.median(into[max(0,end-3):end+1])
            drift.append(float(times[end]))
        errors.append(into)
        sources.append(row["data_sha256"])
    if len(errors)<2:
        raise ValueError("Need at least two matched free-body calibration traces")
    curve = gaussian_filter1d(np.percentile(errors,80,axis=0),3.)
    # Restrict the guard to hand-scale deviations and return to the exact
    # open-grip endpoint. The pose and speed bounds of the fitter still apply.
    width = np.clip(curve+.012,.012,.085)
    evidence = dict(sources=sources,report_sha256=digest(results/"report.json"),
                 samples=len(errors),early_object_drift_s=drift,
                 inward_p80_m=curve.tolist(),pre_taper_width_m=width.tolist(),
                 time_s=times[:arrival+1].tolist(),taper_s=.70)
    return width, evidence
