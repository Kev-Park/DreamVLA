"""Prepare explicit body, hand and object arrays from selected reconstructions."""
import argparse
import ast
import json
from pathlib import Path

import numpy as np

from .spec import digest


def body_names():
    repo = Path(__file__).resolve().parents[2]
    src = repo / "Training/source/isaaclab_tasks/isaaclab_tasks/utils/motion_lib/motion_lib_base.py"
    for node in ast.parse(src.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "JointNamesOrder" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("Missing body joint order")


def prepare(run, output):
    run, output = run.resolve(), output.resolve()
    body = body_names()
    fingers = [f"{side}_hand_{digit}_{i}_joint"
               for side in ("left", "right") for digit, count in
               (("thumb", 3), ("index", 2), ("middle", 2)) for i in range(count)]
    if len(body) != 29 or len(set(body + fingers)) != 43:
        raise ValueError("Unexpected DreamControl joint schema")
    output.mkdir(parents=True, exist_ok=False)
    clips = []
    for folder in sorted(run.glob("clip0[1-6]")):
        pipeline = json.loads((folder / "pipeline.json").read_text())
        if not pipeline["complete"] or pipeline["status"] != "review":
            raise ValueError("Unfinished reconstruction")
        selected = next(s for s in pipeline["stages"] if s["folder"] == pipeline["result"])
        source = folder / pipeline["result"]
        for name, expected in selected["sha256"].items():
            if digest(source / name) != expected:
                raise ValueError("Changed stage artifact: " + str(source / name))
        report = json.loads((source / "report.json").read_text())
        with np.load(source / "refined.npz") as robot, np.load(source / "object_world.npz") as obj:
            time, q = robot["time"], robot["qpos"]
            names = list(robot["joint_names"][1:])
            if set(names) != set(body + fingers) or q.shape != (len(time), 50):
                raise ValueError("Robot joint schema mismatch")
            np.testing.assert_array_equal(time, obj["time"])
            np.testing.assert_allclose(time, np.arange(len(time)) / 30, atol=1e-5)
            np.testing.assert_allclose(np.linalg.norm(q[:, 3:7], axis=1), 1, atol=1e-5)
            data = dict(time=time, root_pose_wxyz=q[:, :7],
                        body_joint_positions=q[:, [7 + names.index(n) for n in body]],
                        finger_joint_positions=q[:, [7 + names.index(n) for n in fingers]],
                        object_pose_wxyz=np.c_[obj["position"], obj["quaternion_wxyz"]],
                        body_joint_names=np.array(body), finger_joint_names=np.array(fingers))
            if not all(np.isfinite(data[k]).all() for k in
                       ("time", "root_pose_wxyz", "body_joint_positions",
                        "finger_joint_positions", "object_pose_wxyz")):
                raise ValueError("Nonfinite reference")
            restored = q.copy()
            for key, order in (("body_joint_positions", body), ("finger_joint_positions", fingers)):
                restored[:, [7 + names.index(n) for n in order]] = data[key]
            np.testing.assert_array_equal(restored, q)
        file = output / (folder.name + ".npz")
        np.savez(file, **data)
        clips.append(dict(clip=folder.name, selected=pipeline["result"],
                          frames=len(time), last_timestamp_s=float(time[-1]),
                          reference=file.name, reference_sha256=digest(file),
                          source=str(source), source_sha256=selected["sha256"],
                          active_hands=list(report["hands"]), mass_kg=report["mass_kg"],
                          contact_interval=report["contact_interval"],
                          capture_inputs=report["input_sha256"], frame=report["frame"],
                          robot_transform=report["robot_transform"],
                          object_transform=report["object_transform"]))
    if [r["clip"] for r in clips] != [f"clip{i:02}" for i in range(1, 7)]:
        raise ValueError("Expected all six unique clips")
    manifest = dict(schema_version=1, status="reference_preparation_only",
                    training_started=False, frame="per-clip room world, Z-up meters, active wxyz",
                    source_rate_hz=30, simulation_control_rate_hz=50,
                    legacy_height_shift_applied=False, legacy_xy_recenter_applied=False,
                    time_resampling_applied=False, clips=clips)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = prepare(args.run, args.output)
    print([(c["clip"], c["frames"], c["active_hands"]) for c in report["clips"]])


if __name__ == "__main__":
    main()
