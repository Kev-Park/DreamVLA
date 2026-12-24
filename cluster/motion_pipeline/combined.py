"""Run the capture-to-G1 kinematic stages without any prior trial selection."""
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .kinematic import resolve
from .run import save
from .spec import digest
from .quality import retry_evidence, score


def read(path):
    return json.loads(path.read_text())


def verify_ik(spec, inputs, folder):
    report = read(folder / "report.json")
    audit = read(folder / "source_view.json")
    if not (report.get("complete") and report["stage"] == "refine"
            and report["schema_version"] == 2 and report["hands"] == inputs["hands"]
            and report["clip"] == inputs["clip"] == audit["clip"]
            and read(folder / "terminal.json")["exit_code"] == 0):
        raise ValueError("Expected a completed IK export from this capture")
    recorded = report["input_sha256"]
    paths = [spec, inputs["scene"] / "scene.xml"]
    paths += [inputs[k] for k in ("registration", "association", "holosoma",
                                   "human_view", "object", "replay", "video")]
    if not all(str(path) in recorded for path in paths):
        raise ValueError("IK did not use these capture inputs")
    for hashes in (recorded, audit["input_sha256"]):
        for name, expected in hashes.items():
            if digest(name) != expected:
                raise ValueError("Changed IK input or output: " + name)
    for name in ("refined.npz", "repair.json", "grounded.npz", "object_world.npz", "arm_trial.json"):
        if str(folder / name) not in audit["input_sha256"]:
            raise ValueError("Missing IK evidence: " + name)
    check_object(inputs["object"], folder)
    return report


def check_object(source, folder):
    with np.load(source) as a, np.load(folder / "object_world.npz") as b:
        for key in ("time", "position", "quaternion_wxyz"):
            np.testing.assert_array_equal(a[key], b[key])


def is_tabletop(ik):
    # Use the initial support geometry measured by ContactView, never clip IDs.
    if ik["hands"] != ["right"]:
        return False
    samples = ik["stages"]["refined"]["tabletop"]["samples"]
    distance, height, margin = np.median(samples[:5], axis=0)
    return bool(distance < .01 and abs(height) < .01 and margin >= 0)


def needs_retry(report, summary):
    return retry_evidence(report, summary)


def checked_result(folder, parent, inputs):
    report = read(folder / "report.json")
    if not report["complete"] or report["clip"] != inputs["clip"] or report["parent"] != str(parent):
        raise ValueError("Incomplete or unrelated stage output")
    check_object(inputs["object"], folder)
    with np.load(parent / "refined.npz") as a, np.load(folder / "parent.npz") as b, \
            np.load(folder / "refined.npz") as q:
        for k in ("time", "joint_names", "qpos"):
            np.testing.assert_array_equal(a[k], b[k])
        for k in ("time", "joint_names"):
            np.testing.assert_array_equal(a[k], q[k])
        if not np.isfinite(q["qpos"]).all():
            raise ValueError("Nonfinite robot trajectory")
    audit = read(folder / "grasp.json")
    stats = audit["refined"]
    contacts = stats["collision_240hz"]
    limit = report["stages"]["refined"]["limit_violation_rad"]
    return dict(folder=folder.name, parent=parent.name, summary=stats["summary"],
                supported_pairs=sum(r["pair"] and r["static"] for r in stats["frames"]),
                collision_240hz=contacts, limit_violation_rad=limit,
                support_range_m=stats["support_range_m"],
                jerk=audit["comparison"]["candidate"]["joint_jerk_rms_rad_s3"],
                clear=contacts["samples_over_1um"] == 0 and limit <= 1e-6,
                sha256={p.name: digest(p) for p in folder.iterdir()
                        if p.suffix in {".npz", ".json", ".jpg", ".mp4"}})


def execute(spec, output):
    """A fresh run, or continue after a completed, verified --stage refine in output/ik."""
    spec, output = spec.resolve(), output.resolve()
    inputs = resolve(spec)
    output.mkdir(parents=True, exist_ok=True)
    if any(p.name not in {"ik", "attempts.jsonl"} for p in output.iterdir()):
        raise FileExistsError("Use a fresh destination or a standalone IK checkpoint")
    started = time.monotonic()
    manifest = dict(clip=inputs["clip"], spec_sha256=digest(spec), status="running",
                    accepted=False, executable=False, complete=False, stages=[],
                    revision=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                     cwd=Path(__file__).parent, text=True).strip())
    path = output / "pipeline.json"
    path.touch(exist_ok=False)

    def record(state):
        manifest.update(stage=state, elapsed_seconds=round(time.monotonic()-started, 2))
        save(path, manifest)
        print(inputs["clip"], state, flush=True)

    try:
        record("ik")
        ik = output / "ik"
        manifest["resumed_ik"] = ik.exists()
        if not ik.exists():
            subprocess.run([sys.executable, "-m", "cluster.motion_pipeline.run", str(spec),
                            str(ik), "--stage", "refine"], check=True)
        base = verify_ik(spec, inputs, ik)
        table = is_tabletop(base)
        manifest.update(ik=base["metrics"], tabletop=table, ik_report_sha256=digest(ik/"report.json"))
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from review_world_motion import run

        def stage(name, parent, **options):
            record(name)
            folder = output / name
            folder.mkdir()
            args = dict(inputs, object=ik / "object_world.npz", parent=parent,
                        mode="grasp", probe=False, reuse_ik_review=True, **options)
            run(inputs["clip"], folder, args)
            result = checked_result(folder, parent, inputs)
            manifest["stages"].append(result)
            record(name + "_done")
            return result

        first = stage("grasp", ik, grip="reach" if table else "centered", retry=None)
        if not first["clear"]:
            raise ValueError("No grasp cleared the sampled penetration and joint-limit checks")
        normal = stage("final", output / "grasp", normal_pass=True, over_edge=table)
        trials = [first, normal]
        selected = max(trials, key=score)
        # Use the complete post-normal audit. A nearby hand can still lack support.
        if needs_retry(read(output / "grasp" / "report.json"), selected["summary"]):
            second = stage("retry", ik, grip="centered" if table else "balanced",
                           retry=output / "grasp")
            trials.append(second)
            if second["clear"]:
                trials.append(stage("retry_normal", output / "retry",
                                    normal_pass=True, over_edge=table))
        selected = max(trials, key=score)
        manifest.update(complete=True, status="review", result=selected["folder"],
                        selected_grip="retry" if selected["folder"].startswith("retry") else "grasp",
                        selection_policy="clear, supported digit pairs, pair, static, near, drift, jerk",
                        selection_scores={t["folder"]: list(score(t)) for t in trials})
        record("review")
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        record(manifest["stage"])
        raise
    return 0
