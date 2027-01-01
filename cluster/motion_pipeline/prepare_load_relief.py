"""Generate small, native-contact-informed arm proposals around a measured pickup.

The simulator reports shape overlap at the start of each substep. Reconstruct
that pose, find the offending *surface* normal, and extrapolate clearance
changes using the upstream joints. Finger motor commands and all other body
channels remain independent of the measurements. A proposal is a diagnostic
hypothesis; only a fresh replay of a frozen reference can qualify it.
"""
import argparse
import copy
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .reference_diagnostics import RegisteredModel, digest
from .refit_contact_transition import arm, fade


def clusters(depth, threshold, dt, merge_s=.075):
    """Group only failures on the same link and keep the worst trace sample."""
    events = []
    for j in np.flatnonzero(depth.max(axis=0) > threshold):
        ii = np.flatnonzero(depth[:, j] > threshold)
        for group in np.split(ii, 1 + np.flatnonzero(np.diff(ii)*dt > merge_s)):
            i = group[depth[group, j].argmax()]
            events.append((int(i), int(j)))
    return sorted(events)


def arm_clearance(model, q, obj, names, body_name):
    model.pose(q, obj, names, collisions=False)
    # Native cooked convex components, including the inner faces of a grip.
    m, d = model.m, model.d
    b = m.body(body_name).id
    ids = [k for k in range(m.ngeom) if m.geom_bodyid[k] == b and model.enabled(k)]
    gap = model.gaps(ids, distance_limit=.025)
    if not gap["pair"] or gap["gap_m"] > .001:
        return None
    pa, pb = np.asarray(gap["witness_world"])
    normal = np.sign(gap["gap_m"]) * (pa-pb)
    if np.linalg.norm(normal) < 1.e-8:
        return None
    normal /= np.linalg.norm(normal)
    jac = np.zeros((3, m.nv))
    mj.mj_jac(m, d, jac, None, model.R.T @ (pa-model.t), b)
    dofs = [m.jnt_dofadr[m.joint(name).id] for name in names[:29]]
    g = normal @ model.R @ jac[:, dofs]
    g[[i for i,n in enumerate(names[:29]) if not arm(n)]] = 0.
    return dict(link=body_name, geom=gap["pair"], clearance_m=gap["gap_m"],
                outward_normal_in_object=Rotation.from_quat(obj[[4,5,6,3]]).inv().apply(normal).tolist(),
                jacobian_m_per_rad=g.tolist())


def measured_events(model, trace, fields):
    t, q, _, names = model.load()
    T = trace["time"]
    depth = -trace["native_contact_min_separation"]
    events = []
    for i, j in clusters(depth, .0028, float(T[1]-T[0])):
        if i < 1 or T[i] >= t[-1]:
            continue
        link = fields[j]
        if not any(link.startswith(h + "_") for h in model.clip["active_hands"]):
            continue
        # After native step i-1 the fingers and object keep their measured
        # poses, then the body is prescribed at the previous clock sample.
        x = trace["qpos"][i-1].astype(float)
        k = min(int(T[i-1]*30), len(t)-2)
        u = T[i-1]*30 - k
        x[:7] = (1.-u)*q[k,:7] + u*q[k+1,:7]
        x[3:7] /= np.linalg.norm(x[3:7])
        x[7:36] = trace["body_target"][i-1]
        hit = arm_clearance(model, x, trace["object_pose_wxyz"][i-1].astype(float), names, link)
        if hit is not None:
            hit.update(time_s=float(T[i-1]), sdk_depth_m=float(depth[i,j]))
            events.append(hit)
    return events


def bound_delta(q, delta, lo, hi):
    # Intersect with joint limits and the adjacent 30 Hz velocity budget
    # in each direction, without modifying any historically fixed samples.
    raw = np.clip(q + delta, lo, hi) - q
    raw[abs(delta)<1.e-12] = 0.
    v = np.diff(q,axis=0)
    bound = np.maximum(7.2/30, abs(v))
    lower, upper = -bound-v, bound-v
    # Compute the feasible displacement interval for every suffix. Zero
    # always belongs to it, so an exactly locked sample remains locked.
    a, b = np.minimum(raw,0.), np.maximum(raw,0.)
    for idx in range(len(q)-2,-1,-1):
        a[idx] = np.maximum(a[idx], a[idx+1]-upper[idx])
        b[idx] = np.minimum(b[idx], b[idx+1]-lower[idx])
    raw[0] = np.clip(raw[0],a[0],b[0])
    for idx in range(1,len(q)):
        raw[idx] = np.clip(raw[idx], np.maximum(a[idx],raw[idx-1]+lower[idx-1]),
                          np.minimum(b[idx],raw[idx-1]+upper[idx-1]))
    return raw


def propose(q, t, names, limits, events, config):
    width, scale, mix = config["halfwidth_s"], config["scale"], config["proximal"]
    weights = np.array([1. if "wrist" in n else mix if arm(n) else 0. for n in names[:29]])
    delta = np.zeros_like(q)
    influence = np.zeros_like(q)
    for k,ev in enumerate(events):
        g = np.array(ev["jacobian_m_per_rad"])
        defect = ev["sdk_depth_m"] - .002
        cost = weights * g
        # Damped minimum norm solution. Propose joint edits in the range
        # supported by the measured gradient, with a C2 join to the prior.
        e = config.get("coefficients", [1.] * len(events))[k]
        direction = scale * e * defect * cost / (g @ cost + .012**2)
        direction = np.clip(direction, -.065, .065)
        kernel = fade(1. - abs((t-ev["time_s"]-config.get("delay_s", 0.))/width))
        delta += kernel[:,None] * direction
        influence += kernel[:,None] * (abs(g) > 1.e-8)
    delta /= np.maximum(1.,influence)
    delta[:2] = delta[-2:] = 0.
    lo, hi = limits.T
    out = q + bound_delta(q, delta, lo, hi)
    out[delta == 0.] = q[delta == 0.]
    np.testing.assert_array_equal(out[:2], q[:2])
    assert np.max(abs(out-q)) < .095
    assert np.max(abs(np.diff(out,axis=0)) - np.maximum(.24, abs(np.diff(q,axis=0)))) < 1.e-7
    assert np.max(np.maximum(lo-out,out-hi)) < 1.e-6
    return out


def designs(count, control_slot, n, batch):
    # Structured offsets and a small low-discrepancy space when contacts
    # need different signs or strengths. Always keep the matched baseline.
    from scipy.stats import qmc
    experiment = []
    for h in (.20,.36,.62,.12):
        for w in (.0,.09):
            for scale in (.55,1.05,1.55,2.15):
                experiment.append(dict(halfwidth_s=h,scale=scale,proximal=w))
    if batch:
        rng = qmc.Sobol(n+3, scramble=True, seed=1009+batch)
        samples = rng.random_base2(5)
        experiment = [dict(halfwidth_s=float(.12+.42*x[0]),proximal=float(.16*x[1]**2),
                           scale=1.,delay_s=float(.14*(x[2]-.5)),coefficients=(2.8*x[3:]-.35).tolist())
                      for x in samples]
    ctrl = dict(halfwidth_s=.2, scale=0., proximal=0.)
    if batch:
        # At the previous acquisition slot, test an intermediate reduction
        # using both wrist and arm. Keep an unedited control in a second slot.
        experiment[control_slot] = dict(halfwidth_s=.285,scale=1.,proximal=.035)
        experiment[(control_slot+1)%count] = ctrl
    else:
        experiment[control_slot] = ctrl
    return experiment[:count]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("probe","cooked","output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--case-data", required=True)
    parser.add_argument("--batches", type=int, default=2)
    args = parser.parse_args()
    doc = json.loads((args.probe/"report.json").read_text())
    assert doc["complete"] and doc["articulation_kinematics_flushed_before_step"]
    case, = [v for v in doc["cases"] if v["data"] == args.case_data]
    assert case["profile"]["parameters"] == [0.]*8 and case["profile"]["playback_rate"] == 1.
    raw = args.probe/args.case_data
    assert digest(raw) == case["data_sha256"]
    assets = Path(doc["assets_path"])
    assert digest(assets) == doc["assets_sha256"]
    bundle = json.loads(assets.read_text())
    root = Path(bundle["reference_dir"])
    assert digest(root/"manifest.json") == doc["reference_manifest_sha256"]
    manifest = json.loads((root/"manifest.json").read_text())
    clip, = [v for v in manifest["clips"] if v["clip"] == case["clip"]]
    spec = dict(path=str(args.cooked.resolve()), sha256=digest(args.cooked))
    model = RegisteredModel(root, dict(clip, native_cooked_hand_collision=spec))
    with np.load(raw) as z:
        events = measured_events(model, dict(z), doc["robot_contact_filter_bodies"])
    assert events, "No verified native contact fault to refine"
    t, Q, _, names = model.load()
    q = Q[:, 7:36]
    limits = np.array([model.m.joint(name).range for name in names[:29]])
    n = len(doc["profiles"])
    ck = manifest["clips"].index(clip)
    slot = int(case["env_id"])//6
    assert n == 32 and case["data"] == f"{clip['clip']}_profile{slot}_iteration0.npz"
    assert ck+6*slot == case["env_id"]
    if "recorded_environment_selection" in doc:
        sel = next(x for x in doc["recorded_environment_selection"] if x["env_id"] == case["env_id"])
        assert sel["profile_slot"] == slot and sel["clip"] == clip["clip"]
    args.output.mkdir(parents=True,exist_ok=False)
    report = dict(complete=False, method=__doc__, source_case=case, cooked=spec, events=events,
                  source_report_sha256=digest(args.probe/"report.json"), batches=[])
    for i in range(args.batches):
        folder = args.output/f"group{i}"
        folder.mkdir()
        plans = designs(n, slot, len(events), i)
        body = np.stack([propose(q,t,names,limits,events,v) for v in plans])
        controls = [k for k,v in enumerate(plans) if not v["scale"]]
        for k in controls:
            np.testing.assert_array_equal(body[k],q)
        bank = folder/"proposals.npz"
        np.savez(bank, body=body, time=t, joint_names=names[:29])
        data = dict(clip=clip["clip"], path=str(bank.resolve()), sha256=digest(bank),
                    reference_sha256=digest(root/clip["reference"]), designs=plans)
        trial = copy.deepcopy(bundle)
        trial.pop("full_pickup_validation", None)
        trial["physics_validated"] = False
        trial["pickup_probe"] = dict(record_env_ids=list(range(ck,6*n,6)),arm_reference_banks=[data],
            profiles=[dict(parameters=[0.]*8, label=f"arm_gradient_{i}_{k}") for k in range(n)])
        (folder/"bundle.json").write_text(json.dumps(trial,indent=2))
        report["batches"].append(dict(proposals=data, controls=controls,
            peak_step_rad=float(abs(np.diff(body,axis=1)).max()), peak_edit_rad=float(abs(body-q).max())))
    report["complete"] = True
    (args.output/"report.json").write_text(json.dumps(report,indent=2))
    print("SURFACE_GRADIENTS",clip["clip"],[(v["link"],round(v["time_s"],3)) for v in events],flush=True)


if __name__ == "__main__":
    main()
