"""Audit an entire crossover, including misses, with the independent robot model.

A blocked design separates command effects from the layout of the simulator.
Raw episodes, score sheets, treatment labels, actor weights and the randomized
plan must all agree. These are repeated simulator tests on six seen motions,
not six times the number of slots independent demonstrations.
"""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .contact_score import load_episode, hand_body
from .reference_diagnostics import RegisteredModel, digest
from .lift_validation import tail


def replay(model, z, clip, contact):
    """Batch the frame changes of basis, then run the same collision query at 200 Hz."""
    m, d = model.m, model.d
    names = z["joint_names"].tolist()
    jt = [m.joint(n).id for n in names]
    cols = m.jnt_qposadr[jt]
    q, o, ts = z["qpos"].astype(float), z["object_pose_wxyz"].astype(float), z["time"]
    rot = Rotation.from_matrix(model.R.T)
    def registered(x):
        return np.c_[(x[:,:3]-model.t) @ model.R,
            (rot*Rotation.from_quat(x[:,[4,5,6,3]])).as_quat()[:,[3,0,1,2]]]
    pelvis, obj = registered(q), registered(o)
    det = {}
    depths = np.zeros((len(ts),2))
    ips = np.zeros((len(ts),2,3))
    footids = [model.ankles[s] for s in ("left","right")]
    for i,t in enumerate(ts):
        d.qpos[:7] = pelvis[i]
        d.qpos[cols] = q[i,7:]
        d.mocap_pos[model.mocap] = obj[i,:3]
        d.mocap_quat[model.mocap] = obj[i,3:7]
        mj.mj_fwdPosition(m,d)
        ips[i] = d.xpos[footids]
        for h in model.collisions():
            if h["category"] == "object_room":
                continue
            if h["category"] == "robot_room" and any("ankle" in n for n in h["bodies"]):
                continue
            hand = h["category"] == "object_robot" and any(hand_body(n,clip) for n in h["bodies"])
            j = int(hand)
            depths[i,j] = max(depths[i,j],h["depth_m"])
            key = ("hand" if hand else "other", *sorted(h["bodies"]))
            if key not in det or det[key]["depth_m"] < h["depth_m"]:
                det[key] = dict(time_s=float(t),**h)
    peaks = depths.max(0)
    times = {key:int(mask.sum()) for key,mask in [
        ("other",depths[:,0]>=.001),("hand",depths[:,1]>=.003),
        ("early", (depths[:,0]>=.001)&(ts<contact-.18)),
        ("closure", (depths[:,0]>=.001)&(abs(ts-contact)<=.18)),
        ("late", (depths[:,0]>=.001)&(ts>contact+.18))]}
    worst = sorted([v for k,v in det.items() if k[0]=="other"],key=lambda v:-v["depth_m"])
    soft = sorted([v for k,v in det.items() if k[0]=="hand"],key=lambda v:-v["depth_m"])
    return dict(passed=bool(peaks[0]<.001 and peaks[1]<.003),samples=len(ts),
        hand=soft[0] if soft else None, unwanted=worst[0] if worst else None,
        peak_by_body=worst, over_depth_samples=times, max_depth_mm=(1000*peaks).tolist(),
        ankle_origin_travel_m=np.max(np.linalg.norm(ips-ips[0], axis=2),axis=0).tolist())


def kinematics(model,z):
    names=z["joint_names"].tolist()
    ids=[model.m.joint(n).id for n in names]
    lower,upper=model.m.jnt_range[ids].T
    q=z["qpos"][:,7:].astype(float)
    arm=np.array([any(tag in n for tag in ("shoulder","elbow","wrist")) for n in names])
    fingers=np.arange(len(names))>=29
    assert sum(arm)==14 and not (arm&fingers).any()
    stats={}
    for key,mask in (("arm",arm),("fingers",fingers),("other_body",~(arm|fingers))):
        x=q[3::4,mask]
        v=np.diff(x,axis=0)*50
        a=np.diff(v,axis=0)*50
        j=np.diff(a,axis=0)*50
        over=np.maximum(q[:,mask]-upper[mask],lower[mask]-q[:,mask])
        rms=lambda y:float(np.mean(y*y)**.5) if len(y) else None
        stats[key]=dict(peak_speed_rad_s=float(abs(v).max(initial=0.)),rms_acc_rad_s2=rms(a),
                   rms_jerk_rad_s3=rms(j),max_joint_excess_rad=float(over.max(initial=0.)))
    return stats


def block(args):
    root, refs, clip, rows = args
    model = RegisteredModel(refs,clip)
    t,q,o,names = model.load()
    out = []
    for row in rows:
        z = load_episode(root/"results",row)
        assert len(z["time"]) == row["frames"]
        g = replay(model,z,clip,row["preclose_motion_time_s"])
        if row["dense"]:
            compared = row["dense"]
            assert g["passed"] == compared["passed"] and g["samples"] == compared["samples"]
            for k in ("hand","unwanted"):
                assert abs((g[k] or {}).get("depth_m",0.) -
                           (compared[k] or {}).get("depth_m",0.)) < 1.e-6
        tr = bool(row["complete_episode"] and row["carry_unsupported"]>=.9 and
                  row["carry_contact"]>=.8 and row["carry_near"]>=.8 and
                  row["end_error_m"]<.05 and row["end_mechanism"])
        assert (tr and row["end_stable"]) == row["task_pass"]
        out.append(dict(job=root.name,clip=clip["clip"],slot=row["slot"],env_id=row["env_id"],
                   variant=row["variant"],sha256=row["data_sha256"],geometry=g,
                   continuity=kinematics(model,z),transport_before_stability=tr,
                   tail=tail(z["time"],z["object_pose_wxyz"]),task=row["task_pass"],
                   native=row["native_pass"],all_pass=row["all_pass"]))
    return out


def audit(plan, jobs, output, workers):
    d=json.loads(plan.read_text())
    assert len(jobs)==len(d["banks"])==len(d["choices"])
    assert len(set(j.name for j in jobs))==len(jobs)
    evidence=dict(complete=False,method=__doc__,plan_sha256=digest(plan),cases=[],jobs={},
                  physics_rate_hz=200,derivatives_rate_hz=50)
    common=None
    work=[]
    groups=defaultdict(list)
    for root,bank in zip(jobs,d["banks"]):
        report=root/"results/report.json"
        source=root/"audit/scores.json"
        doc=json.loads(report.read_text())
        scores=json.loads(source.read_text())
        name=root.name
        assert doc["complete"] and scores["complete"] and scores["report_sha256"]==digest(report)
        assert digest(bank["path"])==doc["command_bank_sha256"]==bank["sha256"]
        info=json.loads(Path(bank["path"]).read_text())
        assert info["balanced"]["source_sha256"]==d["source_sha256"]
        assert not doc["artificial_support"] and not doc["body_prescribed"]
        assert not doc["disabled_colliders"] and doc["object_pose_writes_after_initialization"]==0
        assert doc["physics_dt"]==.005 and doc["control_dt"]==.02 and doc["gravity"]==[0.,0.,-9.81]
        stable=[doc[k] for k in ("manifest_sha256","sonic_sha256","checkpoints","seed",
                "observation_noise","assets_sha256","episode_protocol","gravity")]
        if common is None:
            common=stable
        assert stable==common
        refs=Path(doc["reference_dir"])
        assert digest(refs/"manifest.json")==doc["manifest_sha256"]
        evidence["jobs"][name]=dict(report=digest(report),scores=digest(source),bank=bank["sha256"])
        assert len(scores["rows"])==6*d["copies"]
        for clip in json.loads((refs/"manifest.json").read_text())["clips"]:
            rows=[r for r in scores["rows"] if r["clip"]==clip["clip"]]
            rowplan,=[p for p in info["clips"] if p["clip"]==clip["clip"]]
            assert sorted(r["slot"] for r in rows)==list(range(d["copies"]))
            for row in rows:
                assert row["variant"]==rowplan["variants"][row["slot"]]
                groups[(row["clip"],row["slot"],row["env_id"])].append(row["variant"])
            work.append((root,refs,clip,rows))
    assert len(groups)==6*d["copies"]
    assert all(sorted(x)==sorted(d["choices"]) for x in groups.values())
    evidence["conditions"]=d["choices"]
    evidence["matched_slots"]=len(groups)
    output.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for piece in pool.map(block,work):
            print(piece[0]["job"],piece[0]["clip"],len(piece),
                  "geometry",sum(v["geometry"]["passed"] for v in piece),flush=True)
            evidence["cases"].extend(piece)
            (output/"progress.json").write_text(json.dumps(evidence,allow_nan=False))
    evidence["complete"]=True
    (output/"all_slots.json").write_text(json.dumps(evidence,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("jobs",nargs="+",type=Path)
    p.add_argument("--workers",type=int,required=True)
    audit(**vars(p.parse_args()))
