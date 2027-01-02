"""Lock clip-specific prescriptions, audit component ablations and export a replay.

Only the diagnostic commands are changed. This never modifies demonstration
files, the policy, the physics or training. A clip with no accepted prescription
stays on the original control. Repeated simulator slots measure repeatability
on these clips, not uncertainty across different demonstrations.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .balanced_commands import build
from .freeze_commands import content
from .reference_diagnostics import digest

LABELS = ["control","body","digits","paired"]
COMMON = ("manifest_sha256", "coupled", "ramp_approach")
ROLES = ("clip","file","active_hands","timing")
CHECKS = ("manifest_sha256","assets_sha256","sonic_sha256","checkpoints","seed",
          "observation_noise","gravity","protocol","episode_protocol")


def read(f):
    return json.loads(f.read_text())


def checked(f, sha):
    if digest(f)!=sha:
        raise ValueError(f"Changed artifact {f}")
    return read(f)


def put(f, record):
    f.write_text(json.dumps(record,indent=2,allow_nan=False))


def lookup(rows, clip):
    one, = [e for e in rows if e["clip"]==clip]
    return one


def take(folder,row,label):
    """Require the same concrete trajectory in every repeated slot."""
    ix = [i for i,v in enumerate(row["variants"]) if v==label]
    assert ix
    f = folder/row["file"]
    assert f.parent.resolve()==folder.resolve() and digest(f)==row["sha256"]
    with np.load(f,allow_pickle=False) as a:
        body = a["delta"][ix]
        drive = a["motor"][ix]
        assert (body==body[:1]).all() and (drive==drive[:1]).all()
        names = dict(names=a["names"],finger_names=a["finger_names"])
    clock = row["settle_time_s"].get(label)
    key = content(body[0],drive[0],clock)
    if label=="control":
        assert not body.any() and not drive.any() and clock is None
    return body[0],drive[0],names,clock,key


def freeze(output, picks, seed):
    """Pick only prequalified commands, before any new confirmation rollouts."""
    spec = {clip:(Path(src),v) for clip,src,v in picks}
    assert len(spec)==len(picks)>0
    anchor = read(next(iter(spec.values()))[0]/"bank.json")
    plan = {k:anchor[k] for k in COMMON}
    assert anchor["complete"] and not anchor.get("online")
    clips = [x["clip"] for x in anchor["clips"]]
    assert set(spec).issubset(clips) and len(set(clips))==len(clips)==6
    plan.update(complete=True,method=__doc__,seed=seed,clips=[])
    output.mkdir(parents=True,exist_ok=False)
    for clip in clips:
        folder,label = spec.get(clip,(next(iter(spec.values()))[0],"control"))
        bank = read(folder/"bank.json")
        assert bank["complete"] and not bank.get("online")
        assert all(plan[k]==bank[k] for k in COMMON)
        receipt = checked(folder/"selection.json",bank["selection_sha256"])
        r = lookup(bank["clips"],clip)
        assert all(r[k]==lookup(anchor["clips"],clip)[k] for k in ROLES)
        ranks = receipt["clips"][clip]
        identity = r["selection"][label]
        old = ranks["mapping"][label]
        assert old==identity["option"] and identity["job"]==receipt["job"]
        rank = ranks["ranking"][old]
        assert rank["eligible"]==identity["eligible"]
        if label!="control":
            assert rank["eligible"] and rank["full"]==rank["count"]>=2
        body,motor,columns,clock,key = take(folder,r,label)
        assert key==rank["command_sha256"]==identity["command_sha256"]
        zero,off,_,_,_ = take(folder,r,"control")
        labels = LABELS*(len(r["variants"])//4)
        assert len(labels)==32
        name = output/r["file"]
        assert name.parent.resolve()==output.resolve()
        np.savez(name,**columns,
                 delta=np.stack([body if l in ("body","paired") else zero for l in labels]),
                 motor=np.stack([motor if l in ("digits","paired") else off for l in labels]))
        out = {k:r[k] for k in ROLES}
        out.update(variants=labels,sha256=digest(name),settle_time_s={},support_ik={},
                   selection=dict(source=str((folder/"bank.json").resolve()),
                         bank_sha256=digest(folder/"bank.json"),source_label=label,**identity),
                   selected=label!="control")
        for l in LABELS:
            joint = label if l in ("body","paired") else "control"
            out["support_ik"][l] = r["support_ik"][joint]
            if joint==label and clock is not None:
                out["settle_time_s"][l] = clock
        assert take(output,out,"paired")[-1]==key
        plan["clips"].append(out)
        print(clip,label,old,key[:12],flush=True)
    put(output/"bank.json",plan)
    build(output/"bank.json",output/"balanced",seed,LABELS)


def confirmation(folder, audit, events, camera, sweep, proof):
    """Collect every slot. Check operator, scene and command identity."""
    doc, evt, cam, surface = map(read,(audit,events,camera,sweep))
    p = checked(folder/"balanced/plan.json",doc["plan_sha256"])
    original = checked(folder/"bank.json",p["source_sha256"])
    assert all(o["complete"] for o in (doc,evt,cam,surface,original))
    assert doc["physics_rate_hz"]==200 and doc["conditions"]==p["choices"]==LABELS
    assert len(p["banks"])==len(doc["jobs"])==len(LABELS)
    assert doc["matched_slots"]==6*p["copies"] and p["copies"]==32
    common = None
    scores = {}
    for job,info in doc["jobs"].items():
        root = audit.parent.parent/job
        report = checked(root/"results/report.json",info["report"])
        tab = checked(root/"audit/scores.json",info["scores"])
        assert report["complete"] and not report["body_prescribed"]
        assert info["report"]==tab["report_sha256"]==evt["jobs"][job]
        assert report["manifest_sha256"]==original["manifest_sha256"]
        assert report["command_bank_sha256"]==info["bank"]
        assert list(report["checkpoints"])==["4999"]
        assert info["report"]==cam["jobs"][job]["report"]==surface["jobs"][job]["report"]
        assert info["bank"]==cam["jobs"][job]["bank"]
        assert info["scores"]==surface["jobs"][job]["audit"]==cam["jobs"][job]["audit"]
        assert tab["complete"] and not report["artificial_support"]
        assert report["object_pose_writes_after_initialization"]==0 and not report["disabled_colliders"]
        assert report["gravity"]==[0.,0.,-9.81]
        identity = {k:report[k] for k in CHECKS}
        if common is None:
            common = identity
        assert identity==common
        bank, = [v for v in p["banks"] if v["sha256"]==info["bank"]]
        f = Path(bank["path"])
        actual = checked(f,info["bank"])
        assert all(actual[k]==original[k] for k in COMMON)
        for x in original["clips"]:
            v = lookup(actual["clips"],x["clip"])
            for l in LABELS:
                assert take(folder,x,l)[-1]==take(f.parent,v,l)[-1]
        trace = read(Path(str(proof)+"_"+job)/"trace.json")
        assert trace["complete"] and trace["report_sha256"]==info["report"]
        assert trace["command_sha256"]==info["bank"]
        records = {e["episode_sha256"]:e for e in trace["entries"]}
        assert len(records)==len(tab["rows"])==6*p["copies"]
        for r in tab["rows"]:
            h = r["data_sha256"]
            assert digest(root/"results"/r["data"])==h
            assert lookup(actual["clips"],r["clip"])["variants"][r["slot"]]==r["variant"]
            assert all(r[k]==records[h][k] for k in ("slot","variant","clip"))
            scores[job,h] = r
    by_key = {(e["job"],e["case_sha256"]):e for e in evt["trials"]}
    frames = {(e["job"],e["sha256"]):e for e in cam["cases"]}
    travel = {(e["job"],e["sha256"]):e for e in surface["cases"]}
    assert len(by_key)==len(frames)==len(doc["cases"])==len(scores)
    chosen = {o["clip"] for o in original["clips"] if o["selected"]}
    result = {o["clip"]:{k:{} for k in LABELS} for o in original["clips"]}
    positions = {}
    for row in doc["cases"]:
        job,sha = row["job"],row["sha256"]
        v,c,i = row["variant"],row["clip"],row["slot"]
        rec, image, r = by_key[job,sha],frames[job,sha],scores[job,sha]
        assert all(s[k]==row[k] for s in (rec,image,r) for k in ("slot","variant","clip"))
        assert r["env_id"]==row["env_id"]==positions.setdefault((c,i),row["env_id"])
        assert row["all_pass"]==r["all_pass"] and row["geometry"]["samples"]==r["frames"]
        assert i not in result[c][v] and 0<=i<p["copies"]
        other = max(row["geometry"]["max_depth_mm"][0],r["maximum_other_depth_mm"])
        excess = max(col["max_joint_excess_rad"] for col in row["continuity"].values())
        sweep_item = travel.get((job,sha))
        if c in chosen:
            assert sweep_item and all(sweep_item[k]==row[k] for k in ("slot","variant","clip"))
        full = bool(rec["full_event"] and row["all_pass"])
        result[c][v][i] = dict(sha256=sha,job=job,slot=i,env_id=r["env_id"],full=full,
            strict=bool(full and other==0. and excess==0.),unwanted_mm=other,limit_rad=excess,
            clearance_mm=None if not sweep_item else sweep_item["min_mm"],
            arm_jerk=row["continuity"]["arm"]["rms_jerk_rad_s3"],
            wrist_pixels=image["video"]["wrist"]["raw_px"])
    assert all(len(items)==p["copies"] for clip in result.values() for items in clip.values())
    return original, common, result

def review_movies(run, evidence, clip):
    """Connect manual review to the exact matched physical recordings."""
    visual = run/"videos/render.json"
    result = read(visual)
    raw = checked(run.parent/(run.name+"_traces")/"report.json",result["evaluation_sha256"])
    assert raw["complete"] and result["complete"] and raw["policy_evaluated"]
    slots = []
    times = []
    files = {}
    for label,variant in (("parent","control"),("candidate","paired")):
        case, = [r for r in raw["cases"] if r["label"]==label and r["clip"]==clip]
        vid, = [r for r in result["videos"] if r["label"]==label and r["clip"]==clip]
        measurement = case["raw_case"]
        assert vid["raw_state_sha256"]==case["data_sha256"] and vid["frames"]>=3
        assert measurement["variant"]==variant
        slots.append(measurement["slot"])
        row = evidence[variant][slots[-1]]
        assert measurement["data_sha256"]==row["sha256"]
        movie = visual.parent/vid["file"]
        assert digest(movie)==vid["sha256"]
        files[label] = dict(movie=str(movie),sha256=vid["sha256"],case_sha256=row["sha256"])
        times.append([vid["three_time_source_timestamps_s"],vid["three_time_motion_timestamps_s"]])
    assert slots[0]==slots[1] and times[0]==times[1] and len(set(times[0][0]))==3
    return dict(slot=slots[0],times=times[0],videos=files,render_sha256=digest(visual))


def decision(rows):
    def counts(label):
        seq = list(rows[label].values())
        return dict(n=len(seq),full=sum(v["full"] for v in seq),strict=sum(v["strict"] for v in seq),
                    min_clearance_mm=min(v["clearance_mm"] for v in seq),
                    median_wrist_px=float(np.median([v["wrist_pixels"] for v in seq])),
                    median_jerk=float(np.median([v["arm_jerk"] for v in seq])))
    totals = {label:counts(label) for label in LABELS}
    trial = totals["paired"]
    # Conservative local retention test. It does not redefine any per-trial
    # score or imply that a command is safe for unobserved demonstrations.
    keep = (2*trial["strict"]>=trial["n"] and trial["min_clearance_mm"]>2.
            and all(trial["full"]>totals[v]["full"] and trial["strict"]>totals[v]["strict"]
                    for v in LABELS if v!="paired"))
    return dict(per_condition=totals,eligible=keep)


def adopt(folder,audit,events,camera,sweep,proof,output,reviews):
    """Retain the combined command only when both checks and review support it."""
    spec = {clip:(Path(run),note) for clip,run,note in reviews}
    assert len(spec)==len(reviews)>0
    src,identity,rows = confirmation(folder,audit,events,camera,sweep,proof)
    selected = {r["clip"] for r in src["clips"] if r["selected"]}
    assert set(spec)<=selected
    evidence = dict(protocol=__doc__,identity=identity,bank_sha256=digest(folder/"bank.json"),
                    records={str(k):digest(k) for k in (audit,events,camera,sweep)},clips={})
    for r in src["clips"]:
        c = r["clip"]
        record = dict(selection=r["selection"],retained=False)
        if c in selected:
            record.update(decision(rows[c]),trials=rows[c])
        if c in spec:
            videos, note = spec[c]
            if not record["eligible"] or not note.strip():
                raise ValueError((c,"not qualified for retention",record.get("per_condition")))
            record.update(review=review_movies(videos,rows[c],c),note=note,retained=True)
        evidence["clips"][c] = record
    output.mkdir(parents=True,exist_ok=False)
    put(output/"acceptance.json",evidence)
    plan = {k:src[k] for k in COMMON}
    plan.update(complete=True,clips=[],method=__doc__,acceptance_sha256=digest(output/"acceptance.json"))
    for r in src["clips"]:
        c = r["clip"]
        original = take(folder,r,"control")
        chosen = "paired" if c in spec else "control"
        trial = take(folder,r,chosen)
        target = output/r["file"]
        np.savez(target,**original[2],delta=np.stack([original[0],trial[0]]),
                 motor=np.stack([original[1],trial[1]]))
        labels = ["control",chosen]
        result = {k:r[k] for k in ROLES}
        result.update(sha256=digest(target),variants=labels,
            settle_time_s={v:r["settle_time_s"][v] for v in labels if v in r["settle_time_s"]},
            support_ik={v:r["support_ik"][v] for v in labels},
            selected=c in spec,applied_command_sha256=trial[-1])
        assert take(output,result,chosen)[-1]==trial[-1]
        plan["clips"].append(result)
        print(c,chosen,trial[-1][:12])
    filename = output/"bank.json"
    put(filename,plan)
    put(output/"study.json",dict(copies=2,checkpoints=["4999"],
        command_bank=dict(path=str(filename.resolve()),sha256=digest(filename))))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with verification assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("freeze")
    a.add_argument("output",type=Path)
    a.add_argument("--pick",dest="picks",nargs=3,action="append",
                   metavar=("CLIP","QUALIFIED_FOLDER","LABEL"),required=True)
    a.add_argument("--seed",type=int,required=True)
    a.set_defaults(function=freeze)
    a = sub.add_parser("adopt")
    for k in ("folder","audit","events","camera","sweep","proof","output"):
        a.add_argument(k,type=Path)
    a.add_argument("--review",dest="reviews",nargs=3,action="append",
                   metavar=("CLIP","RENDER_FOLDER","NOTES"),required=True)
    a.set_defaults(function=adopt)
    args = vars(p.parse_args())
    args.pop("function")(**args)
