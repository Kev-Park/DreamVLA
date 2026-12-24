"""Build an offline paired review from immutable approved and unified G1 exports."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(folder, hashes):
    for filename, expected in hashes.items():
        if hashlib.sha256((folder / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed artifact: {folder / filename}")


def movie(path, frames):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=width,height,nb_frames,r_frame_rate", "-of", "json", str(path)]
    stream, = json.loads(subprocess.check_output(cmd))["streams"]
    if (stream['width'], stream['height'], stream['r_frame_rate'], int(stream['nb_frames'])) != (
            1830, 480, '30/1', frames):
        raise ValueError(f"Unexpected video clock or shape: {path}")
    return base64.b64encode(path.read_bytes()).decode("ascii")


def summarize(folder, clock, hands):
    report = read(folder / "report.json")
    if not report["complete"] or list(report["hands"]) != hands:
        raise ValueError("Incomplete stage or mismatched hands")
    audit = read(folder / "grasp.json")
    normals = (read(folder / "normals.json")["refined"]
               if (folder / "normals.json").exists() else dict(median_deg=None, frames=[]))
    view = read(folder / "source_view.json")
    result = audit["refined"]
    counts = result["summary"].copy()
    samples = result["frames"]
    if [r["frame"] for r in samples] != clock:
        raise ValueError("Mismatched moving frames")
    for key in ["static", "pair", "near"]:
        if sum(int(r[key]) for r in samples) != counts[key]:
            raise ValueError("Inconsistent aggregate: " + key)
    hit = result["collision_240hz"]
    stats = report["stages"]["refined"]
    return dict(**counts, staticFrames=[r["frame"] for r in samples if r["static"]],
                pairFrames=[r["frame"] for r in samples if r["pair"]],
                drift=[round(1000 * r["drift"], 2) for r in samples],
                interval=report["contact_interval"], hits=hit["samples_over_1um"],
                peak_mm=hit["peak_m"] * 1000, limit=stats["limit_violation_rad"],
                support=[round(v * 1000, 3) for v in result["support_range_m"]],
                jerk=round(audit["comparison"]["candidate"]["joint_jerk_rms_rad_s3"], 2),
                maxSpeed=round(stats["peak_joint_speed_rad_s"], 2),
                normals=normals["median_deg"], coverage=len(normals["frames"]),
                wrist=[round(view["candidate_vs_josh"][h + "_wrist"]["median_px"], 1)
                       for h in hands])


def compare(approved, candidate, manifest):
    doc = read(candidate / "pipeline.json")
    if not doc["complete"] or doc["clip"] != manifest["clip"]:
        raise ValueError(f"Incomplete unified run in {candidate}")
    final = candidate / doc["result"]
    verify(approved, manifest["sha256"])
    for trial in doc["stages"]:
        verify(candidate / trial["folder"], trial["sha256"])
    old = read(approved / "report.json")
    new = read(final / "report.json")
    if old["clip"] != new["clip"] or old["clip"] != doc["clip"]:
        raise ValueError("Mismatched clip")
    # Compare exact input bytes even if the directory layout differs.
    for name in ("scene.xml", "collision_scene_receipt.json", "replay_receipt.json", "audit.json",
                 "view_inputs.npz", "dreamcontrol_motion.npz", "association.json", doc["clip"] + ".mov"):
        def sha(report):
            value, = [v for k, v in report["input_sha256"].items() if Path(k).name == name]
            return value
        if sha(old) != sha(new):
            raise ValueError("Different capture evidence: " + name)
    with np.load(approved / "object_world.npz") as a, np.load(final / "object_world.npz") as b:
        for key in ("position", "quaternion_wxyz", "time"):
            np.testing.assert_array_equal(a[key], b[key])
        time = a["time"]
        clock = np.flatnonzero(np.linalg.norm(np.gradient(a["position"], axis=0)*30, axis=1) > .05).tolist()
    n = len(time)
    np.testing.assert_allclose(time, np.arange(n)/30, atol=1e-5)
    with np.load(approved / "refined.npz") as a, np.load(final / "refined.npz") as b:
        for f in (a, b):
            np.testing.assert_array_equal(f["time"], time)
            if not np.isfinite(f["qpos"]).all() or f["qpos"].shape != (n, 50):
                raise ValueError("Invalid robot trajectory")
        np.testing.assert_array_equal(a["joint_names"], b["joint_names"])
        delta = b["qpos"] - a["qpos"]
        root = np.linalg.norm(delta[:, :3], axis=1)*1000
        fingers = np.array(["_hand_" in name for name in a["joint_names"][1:]])
        angle = np.rad2deg(delta[:, 7:])
        changes = dict(root_mm=round(float(np.sqrt(np.mean(root**2))), 1),
                       body_deg=round(float(np.sqrt(np.mean(angle[:, ~fingers]**2))), 2),
                       digits_deg=round(float(np.sqrt(np.mean(angle[:, fingers]**2))), 2))
    hands = list(old["hands"])
    before, after = [summarize(path, clock, hands) for path in (approved, final)]
    old_frames, new_frames = set(before["staticFrames"]), set(after["staticFrames"])
    gain, loss = sorted(new_frames - old_frames), sorted(old_frames - new_frames)
    stages = []
    for step in doc["stages"]:
        folder = candidate / step["folder"]
        report = read(folder / "report.json")
        stages.append(dict(name=step["folder"], mode=report.get("grip_search", "normals"),
                           offset=report.get("retry", {}).get("constant_xy_m", [0, 0]),
                           hits=step["collision_240hz"]["samples_over_1um"],
                           jerk=round(step["jerk"], 1), **step["summary"]))
    return dict(clip=doc["clip"], frames=n, moving=clock, hands=hands,
                tabletop=doc["tabletop"], selection=doc["selected_grip"], result=doc["result"],
                revision=doc["revision"], changes=changes, stages=stages, ik=doc["ik"],
                a=before, b=after, gain=gain, loss=loss,
                hashes=[manifest["sha256"]["refined.npz"],
                        next(s for s in doc["stages"] if s["folder"] == doc["result"])["sha256"]["refined.npz"]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("approved_manifest", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    rows, videos = [], {}
    manifest = read(args.approved_manifest)
    for entry in manifest:
        clip = entry["clip"]
        approved = args.approved_manifest.parent / entry["path"]
        candidate = args.run / clip
        row = compare(approved, candidate, entry)
        rows.append(row)
        media = dict(approved=approved / "refined.mp4", grounded=candidate / "ik/grounded.mp4",
                     ik=candidate / "ik/refined.mp4")
        media.update({s["name"]: candidate / s["name"] / "refined.mp4" for s in row["stages"]})
        if "final" in media:
            media["normal_proposal"] = media["final"]
        media["final"] = candidate / row["result"] / "refined.mp4"
        videos[clip] = {k: movie(f, row["frames"]) for k, f in media.items()}
        print(clip, row["a"]["static"], row["b"]["static"], row["changes"])
    if not rows or len(rows) != len(videos):
        raise ValueError("Expected a unique row for each clip")
    template = Path(__file__).with_name("paired_review.html").read_text(encoding="utf-8")
    data = json.dumps(rows, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    page = template.replace("__ROWS__", data).replace("__MOVIES__", json.dumps(videos))
    args.destination.mkdir(parents=True, exist_ok=True)
    (args.destination / "comparison.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    (args.destination / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
