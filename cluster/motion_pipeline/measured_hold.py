"""Separate grip motion from whole-body movement in a recorded hold.

Use the transforms of the measured robot at every physics step. For each
link compute where the object's old center would go if fixed to that link
for this one step only. Differences between successive predictions add
exactly to the observed displacement. The predictions are diagnostics.
No simulated pose or force is overwritten. A relative displacement can
include rolling, compliance and contact changes as well as slip.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .contact_score import load_episode
from .reference_diagnostics import digest, RegisteredModel


def components(position, rotation, center):
    # Each row tracks the pelvis, torso, wrist and independent object.
    relative = (rotation[1:] @ rotation[:-1].swapaxes(-1, -2))
    prev = center[:-1, None, :] - position[:-1]
    virtual = position[1:] + (relative @ prev[..., None])[..., 0]
    pred = np.concatenate((center[:-1, None], virtual, center[1:, None]), axis=1)
    pieces = np.diff(pred, axis=1)
    np.testing.assert_allclose(pieces.sum(1), np.diff(center, axis=0), atol=1.e-10)
    return pieces


def measure(model, side, doc, z, row):
    links = ["pelvis", "torso_link", side + "_wrist_yaw_link"]
    bodies = [model.m.body(s).id for s in links]
    nidx = [doc["native_link_names"].index(s) for s in links]
    pos, rot = [], []
    names = z["joint_names"].tolist()
    dt = doc["physics_dt"]
    assert dt == .005
    time = z["time"]
    ids = np.flatnonzero(time >= time[-1] - .4)
    assert 76 <= len(ids) <= 82
    observed = z["object_pose_wxyz"][ids].astype(float)
    anchors = {int(n): a[nidx] for n, a in zip(z["native_link_index"], z["native_link_position"])}
    fk = []
    for k in ids:
        model.pose(z["qpos"][k], z["object_pose_wxyz"][k], names, collisions=False)
        pos.append(model.d.xpos[bodies] @ model.R.T + model.t)
        rot.append(model.R @ model.d.xmat[bodies].reshape(-1, 3, 3))
        if k in anchors:
            fk.append(float(np.linalg.norm(pos[-1] - anchors[k], axis=1).max()))
    assert len(fk) >= 7 and max(fk) < .002
    x = observed[:, :3]
    pieces = components(np.asarray(pos), np.asarray(rot), x)
    velocity = np.diff(x, axis=0) / dt
    speed = np.linalg.norm(velocity, axis=1)
    drift = np.linalg.norm(x - x[0], axis=1)
    obj = Rotation.from_quat(observed[:, [4, 5, 6, 3]])
    angular = (obj[:-1].inv() * obj[1:]).magnitude() / dt
    assert row["end_stable"] == bool(speed.max() < .05 and drift.max() < .01 and angular.max() < .25)
    i = int(speed.argmax())
    direction = velocity[i] / max(speed[i], 1.e-10)
    along = pieces[i] @ direction / dt
    assert abs(along.sum() - speed[i]) < 1.e-8
    # Average over five consecutive control actions to reduce solver chatter.
    width = int(round(.1 / dt))
    cumulative = np.cumsum(np.concatenate([np.zeros_like(pieces[:1]), pieces]), axis=0)
    slow = (cumulative[width:] - cumulative[:-width]) / (width * dt)
    slow_v = slow.sum(1)
    denom = np.sum(slow_v**2)
    share = np.einsum("nkc,nc->k", slow, slow_v) / max(denom, 1.e-12)
    return dict(max_fk_mm=max(fk)*1000., peak_before_end_s=float(time[-1]-time[ids[i+1]]),
                peak_speed_mm_s=float(speed[i]*1000), peak_rotation_rad_s=float(angular.max()),
                drift_mm=float(drift.max()*1000), peak_projected_mm_s=(along*1000).tolist(),
                cumulative_mm=(pieces.sum(0)*1000).tolist(), slow_projected_fraction=share.tolist(),
                rms_mm_s=(np.sqrt(np.mean(np.sum(slow**2, axis=2), axis=0))*1000).tolist(),
                peak_index=i, phase_substep=int(ids[i+1]) % 4,
                drift_trace_mm=((x[::4]-x[0])*1000).tolist())


def main(output, jobs, variant, clips):
    proof, records, models = {}, [], {}
    for j in jobs:
        d = j / "results"
        doc = json.loads((d/"report.json").read_text())
        scores = json.loads((j/"audit/scores.json").read_text())
        assert scores["complete"] and doc["complete"] and not doc["body_prescribed"]
        assert digest(d/"report.json") == scores["report_sha256"]
        proof[j.name] = dict(scores=digest(j/"audit/scores.json"), report=scores["report_sha256"])
        refs = Path(doc["reference_dir"])
        assert digest(refs/"manifest.json") == doc["manifest_sha256"]
        cfg = {c["clip"]: c for c in json.loads((refs/"manifest.json").read_text())["clips"]}
        for r in scores["rows"]:
            name = r["clip"]
            if r["variant"] != variant or name not in clips:
                continue
            if not (r["complete_episode"] and r["carry_unsupported"] >= .9 and r["carry_contact"] >= .8
                    and r["carry_near"] >= .8 and r["end_error_m"] < .05 and r["end_mechanism"]
                    and not r["end_supported_target"]):
                continue
            key = (doc["manifest_sha256"], name)
            if key not in models:
                models[key] = RegisteredModel(refs, cfg[name])
            z = load_episode(d, r)
            for side in cfg[name]["active_hands"]:
                result = measure(models[key], side, doc, z, r)
                records.append(dict(job=j.name, clip=name, slot=r["slot"], side=side, variant=variant,
                                    checkpoint=r["checkpoint"], stable=r["end_stable"],
                                    sha256=r["data_sha256"], **result))
    sample = dict(sources=proof, scope=__doc__, components=["pelvis","waist","arm","object_in_hand"],
                  cases=records, complete=True)
    output.mkdir(exist_ok=False, parents=True)
    (output/"hold.json").write_text(json.dumps(sample, indent=2, allow_nan=False))
    print("Hold diagnostics", len(records), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("jobs", type=Path, nargs="+")
    p.add_argument("--variant", required=True)
    p.add_argument("--clips", required=True, nargs="+")
    main(**vars(p.parse_args()))
