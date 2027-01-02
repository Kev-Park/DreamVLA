"""Prepare fixed-slot, fully measured free-body video pairs for tracker_render.

The first recorded PhysX state is at +5 ms. Supply exactly the commanded
initial condition for frame zero in the display. Every subsequent frame is
interpolated from measured poses. Score only the original measured samples.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from .contact_score import geometry, load_episode
from .reference_diagnostics import RegisteredModel, digest


def reset_pose(raw, row, pose, obj, names, reference_order):
    """Rebuild frame zero from the same slot's verified pre-physics state.

    A stance experiment may change the initial root translation and leg
    angles. The original articulation is still the overlay, not this frame.
    """
    out = pose.copy()
    proof = dict(source="reference", translation_m=[0., 0., 0.])
    keys = [k for k in ("initial_placement", "initial_stance") if k in raw]
    if not keys:
        return out, proof
    key, = keys
    start = raw[key]["cases"][row["clip"]][row["slot"]]
    assert start["env_id"] == row["env_id"]
    if key == "initial_stance":
        assert raw[key]["verified"]
        delta = np.asarray(start["translation_m"])
        robot, target = start["robot"], start["object"]
        order = [names.index(n) + 7 for n in reference_order]
        assert len(set(order)) == 29 and len(start["body"]) == 29
        out[order] = start["body"]
    else:
        delta = np.r_[start["translation_xy_m"], 0.]
        robot, target = start["initial_robot_m"], start["initial_object_m"]
    np.testing.assert_allclose(robot, pose[:3] + delta, atol=1.e-5, rtol=0)
    np.testing.assert_allclose(target, obj[:3], atol=1.e-5, rtol=0)
    out[:3] = robot
    assert np.isfinite(out).all()
    proof.update(source=key, translation_m=delta.tolist(),
                 max_body_change_rad=float(np.max(abs(out[7:36]-pose[7:36]))))
    return out, proof


def build(plan, output):
    spec = json.loads(plan.read_text())
    # A crossover may put a condition in a different replica index within
    # its treatment group. Select without looking at any rollout outcome.
    matched = {}
    if any(r.get("match_slot") for r in spec.values()):
        assert len(spec)==2 and all(r.get("match_slot") for r in spec.values())
        groups = []
        for rec in spec.values():
            path = Path(rec["job"])/rec.get("audit","audit")/"scores.json"
            source = json.loads(path.read_text())
            groups.append({clip:{(r["slot"],r["env_id"]) for r in source["rows"]
                     if r["clip"]==clip and r["variant"]==value and r["checkpoint"]==rec["checkpoint"]}
                     for clip,value in rec["variants"].items()})
        a,b = groups
        assert a.keys()==b.keys()
        matched = {clip:min(a[clip]&b[clip]) for clip in a}
    output.mkdir(parents=True, exist_ok=False)
    doc = dict(complete=False, cases=[], protocol=__doc__, specification=spec,
               specification_sha256=digest(plan), policy_evaluated=True)
    if any(r.get("stills") for r in spec.values()):
        assert len(spec)==2 and all(r.get("stills") is True for r in spec.values())
        assert len({tuple(sorted(r["variants"])) for r in spec.values()})==1
        doc.update(stills=True,common_end_s={})
        a,b=[r.get("inspection_motion_s",{}) for r in spec.values()]
        assert a==b and set(a)<=set(next(iter(spec.values()))["variants"])
        doc["inspection_motion_s"]=a
    for label, record in spec.items():
        assert label.isidentifier()
        root = Path(record["job"])
        results = root/"results"
        audit = root/record.get("audit","audit")/"scores.json"
        scores = json.loads(audit.read_text())
        assert scores["complete"] and scores["report_sha256"] == digest(results/"report.json")
        raw = json.loads((results/"report.json").read_text())
        refs = Path(raw["reference_dir"])
        assert raw["manifest_sha256"] == digest(refs/"manifest.json")
        for c in json.loads((refs/"manifest.json").read_text())["clips"]:
            clip = c["clip"]
            if clip not in record["variants"]:
                continue
            eligible = [r for r in scores["rows"] if r["clip"] == clip and
                        r["checkpoint"] == record["checkpoint"] and r["variant"] == record["variants"][clip]]
            if matched:
                row, = [r for r in eligible if (r["slot"],r["env_id"])==matched[clip]]
            else:
                row = sorted(eligible, key=lambda r:r["slot"])[record.get("repeat",0)]
            z = load_episode(results,row)
            m = RegisteredModel(refs,c)
            t, q, o, names = m.load()
            with np.load(refs/c["reference"]) as original:
                q[0,36:] = original["finger_joint_positions"][0]
                first, proof = reset_pose(raw, row, q[0], o[0], names,
                                          original["body_joint_names"].tolist())
            order = [names.index(n)+7 for n in z["joint_names"].tolist()]
            reset = np.r_[first[:7], first[order]]
            assert t[0]==0. and abs(z["time"][0]-.005)<1.e-6
            path = output/(clip+"_"+label+".npz")
            np.savez(path,time=np.r_[0.,z["time"]],qpos=np.vstack((reset,z["qpos"])),
                     object_pose_wxyz=np.vstack((o[0],z["object_pose_wxyz"])),joint_names=z["joint_names"])
            dense = geometry(m,z["time"],z["qpos"],z["object_pose_wxyz"],z["joint_names"].tolist(),c)
            # Numerical continuity on the same 50 Hz physical control clock for all trials.
            y = z["qpos"][3::4,7:].astype(float)
            joints = z["joint_names"].tolist()
            jid = [m.m.joint(n).id for n in joints]
            a,b = m.m.jnt_range[jid].T
            iarm = [k for k,n in enumerate(joints) if any(s in n for s in ["elbow","wrist","shoulder"])]
            dynamics = {}
            for region,ids in [("arm",iarm),("leg_torso",[k for k in range(29) if k not in iarm]),
                               ("finger",list(range(29,43)))]:
                p = y[:,ids]
                v = np.diff(p,axis=0)*50
                acc = np.diff(v,axis=0)*50
                jerk = np.diff(acc,axis=0)*50
                rms = lambda x:float(np.sqrt(np.mean(x*x)))
                over = np.maximum(a[ids]-p,p-b[ids])
                dynamics[region] = dict(max_speed_rad_s=float(abs(v).max()),rms_speed_rad_s=rms(v),
                    rms_acceleration_rad_s2=rms(acc),rms_jerk_rad_s3=rms(jerk),
                    limit_excess_rad=float(max(0,over.max())),control_samples=len(v)+1)
            doc["cases"].append(dict(label=label, clip=clip, motion=row["motion"], data=path.name,
                data_sha256=digest(path), raw_case=row, audit_sha256=digest(audit),
                frame_zero=proof,
                reference_dir=str(refs), reference_manifest_sha256=raw["manifest_sha256"],
                measured_collisions=dense, actual_motion=dynamics, termination=row["termination"],
                contact_review_s=row["preclose_motion_time_s"],
                review_note="Free G1 / "+row["checkpoint"]+" / "+row["variant"]+" / slot "+str(row["slot"])))
            print(label,clip,row["slot"],row["variant"],"geometry",dense["passed"],flush=True)
            if doc.get("stills"):
                end=float(z["time"][-1])
                doc["common_end_s"][clip]=min(end,doc["common_end_s"].get(clip,end))
    if doc.get("stills"):
        for clip in doc["common_end_s"]:
            pair=[c for c in doc["cases"] if c["clip"]==clip]
            assert len(pair)==2
            assert pair[0]["reference_manifest_sha256"]==pair[1]["reference_manifest_sha256"]
            assert pair[0]["contact_review_s"]==pair[1]["contact_review_s"]
            if clip in doc["inspection_motion_s"]:
                t=np.array(doc["inspection_motion_s"][clip],float)
                assert t.shape==(3,) and np.isfinite(t).all() and np.min(np.diff(t))>.034
                assert t[0]>=0. and t[-1]<=doc["common_end_s"][clip]
    doc["complete"]=True
    (output/"report.json").write_text(json.dumps(doc,indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    build(args.plan,args.output)
