"""Render bounded scene checks after manual account/GPU capacity review."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True,
                        help="Previously qualified installation and reference workspace.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    workspace = args.workspace.expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"started": time.time(), "pid": os.getpid(), "checks": [],
              "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
              "completed": False, "human_visual_review": "pending",
              "scope": "Zero-action scene/camera checks; no policy-performance claim"}
    receipt = output / "receipt.json"

    def save():
        receipt.write_text(json.dumps(report, indent=2) + "\n")

    env = dict(os.environ, DREAMVLA_ROOT=str(root), DREAMVLA_BACKEND_ROOT=str(root),
               DREAMVLA_ASSET_ROOT=str(workspace / "assets"),
               DREAMVLA_SONIC_REPO=str(workspace / "workspace/sources/sonic"),
               CUDA_VISIBLE_DEVICES=str(args.gpu), OMNI_KIT_ACCEPT_EULA="YES",
               XLA_PYTHON_CLIENT_PREALLOCATE="false", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONNOUSERSITE="1")
    slots = [sys.executable, str(root / "cluster/gpu_slots.py")]
    owner = str(os.getpid())
    reserved = False
    save()
    try:
        selected = subprocess.check_output([*slots, "reserve", "--owner", owner,
                    "--gpu", str(args.gpu), "--count", "1", "--mb", "45000"], text=True).strip()
        if selected != str(args.gpu):
            raise RuntimeError("Reviewed GPU reservation unavailable")
        reserved = True
        def reference(kind):
            data = json.loads((workspace / "results/references" / kind / "report.json").read_text())
            return Path(data["output"]).parent
        cases = [
            ("pick", "Isaac-Motion-Tracking-Pick-Cam-HOI-v0", root / "TrajGen/sample/Pick_sim2"),
            ("walk_pick", "Isaac-Motion-Tracking-Pick-Cam-HOI-v0", workspace / "results/walk_reference"),
            ("drawer", "DreamVLA-DrawerButton-Open-Drawer-SONIC-Teacher-Repair-v0", reference("stand")),
            ("button", "DreamVLA-DrawerButton-Button-Press-Standing-SONIC-v0", reference("button")),
        ]
        for name, task, refs in cases:
            command = [sys.executable, str(root / "cluster/isaac62/probe_task.py"),
                       "--task", task, "--ref-motions-path", str(refs), "--steps", "128",
                       "--num-envs", "2", "--output", str(output / name), "--device", "cuda:0",
                       "--kit_args", "--portable-root " + str(workspace / "results/render_gpu0/kit")
                       + " --/plugins/carb.tasking.plugin/threadCount=4"]
            row = {"task": name, "command": command, "started": time.time()}
            report["checks"].append(row)
            save()
            with (output / (name + ".log")).open("w") as log:
                process = subprocess.Popen(command, cwd=root / "Training", env=env,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                row["pid"] = process.pid
                save()
                try:
                    row["returncode"] = process.wait(timeout=900)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    row["error"] = "Scene check exceeded 900 seconds"
            row["finished"] = time.time()
            save()
        report["completed"] = all(row.get("returncode") == 0 for row in report["checks"])
    except Exception as error:
        report["error"] = repr(error)
        raise
    finally:
        if reserved:
            subprocess.run([*slots, "release", "--owner", owner, "--gpu", str(args.gpu)], check=True)
        report["finished"] = time.time()
        save()
    return 0 if report["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
