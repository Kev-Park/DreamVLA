"""Bounded release integration checks; run only after account resource review.

These technical fixtures do not measure policy success or training convergence.
The caller supplies the approved interpreters, one GPU and an isolated checkout.
"""

import argparse
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("assets", "references", "simulation", "data", "groot", "groot_resume"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--conversion-python", type=Path)
    parser.add_argument("--groot-python", type=Path)
    parser.add_argument("--base-model", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.expanduser().absolute()
    phase = output / args.phase
    phase.mkdir(parents=True, exist_ok=False)
    report = {"started": time.time(), "phase": args.phase, "checks": [], "completed": False,
              "scientific_performance_claim": False, "source_commit": subprocess.check_output(
                  ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()}
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", XLA_PYTHON_CLIENT_PREALLOCATE="false",
               JAX_PLATFORM_NAME="cpu", PYTHONNOUSERSITE="1")
    probes = root / "cluster/isaac62"

    def save():
        (phase / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")

    def run(name, command, *, gpu=False, kit=False, timeout=900):
        row = {"name": name, "command": [str(x) for x in command], "started": time.time()}
        report["checks"].append(row)
        local_env = dict(env, CUDA_VISIBLE_DEVICES=str(args.gpu) if gpu else "")
        if kit:
            command = [*command, "--kit_args", f"--portable-root {phase / ('kit_' + name)} "
                       "--/plugins/carb.tasking.plugin/threadCount=2"]
            row["command"] = [str(x) for x in command]
        save()
        try:
            with (phase / (name + ".log")).open("w") as log:
                process = subprocess.Popen(list(map(str, command)), cwd=root / "Training",
                                           env=local_env, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                try:
                    process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    raise
            row["returncode"] = process.returncode
            row["passed"] = process.returncode == 0
        except Exception:
            row.update(passed=False, error=traceback.format_exc())
        row["seconds"] = time.time() - row["started"]
        save()

    def probe(name, filename, arguments, **kw):
        run(name, [sys.executable, probes / filename, *arguments], **kw)

    reservation = args.phase in ("assets", "simulation", "groot", "groot_resume")
    owner = str(os.getpid())
    slots = [sys.executable, str(root / "cluster/gpu_slots.py")]
    reserved = False
    save()
    try:
        if reservation:
            selected = subprocess.check_output(
                [*slots, "reserve", "--owner", owner, "--count", "1", "--mb", "45000",
                 "--gpu", str(args.gpu)], text=True).strip()
            if selected != str(args.gpu):
                raise RuntimeError("Reviewed GPU reservation unavailable")
            reserved = True
        if args.phase == "assets":
            if args.conversion_python is None:
                raise ValueError("--conversion-python is required for the data-profile preflight")
            run("robot_usd", [sys.executable, "-m", "dreamvla_drawer_button",
                              "prepare-robot-asset", "--device", "cuda:0"], gpu=True, kit=True)
            run("button_usd", [sys.executable, "-m", "dreamvla_drawer_button",
                               "prepare-button-asset", "--source", root / "Training/assets/Collected_ElevatorLobby",
                               "--source-commit", report["source_commit"], "--build"])
            for stage in ("isaac", "reference", "data"):
                interpreter = args.conversion_python if stage == "data" else sys.executable
                run("doctor_" + stage, [interpreter, "-m", "dreamvla_drawer_button",
                                        "doctor", "--stage", stage])
        elif args.phase == "references":
            for kind in ("stand", "squat", "button"):
                probe(kind, "probe_contributed_reference_ik.py",
                      ["--source-root", root, "--base-root", root / "TrajGen/sample",
                       "--kind", kind, "--output", phase / kind], timeout=1800)
        elif args.phase == "simulation":
            reference_dirs = {
                kind: Path(json.loads((output / "references" / kind / "report.json").read_text())["output"]).parent
                for kind in ("stand", "button")
            }
            probe("configurations", "probe_izat_task_configs.py",
                  ["--output", phase / "configurations", "--device", "cuda:0"], gpu=True, kit=True)
            cases = [
                ("pick", "Isaac-Motion-Tracking-Pick-Cam-HOI-v0", root / "TrajGen/sample/Pick_sim2"),
                ("drawer", "DreamVLA-DrawerButton-Open-Drawer-SONIC-Teacher-Repair-v0",
                 reference_dirs["stand"]),
                ("button", "DreamVLA-DrawerButton-Button-Press-Standing-SONIC-v0",
                 reference_dirs["button"]),
            ]
            for name, task, refs in cases:
                probe(name + "_render", "probe_task.py", ["--task", task, "--ref-motions-path", refs,
                      "--steps", "32", "--num-envs", "2", "--output", phase / (name + "_render"),
                      "--device", "cuda:0"], gpu=True, kit=True)
            for task, kind in (("drawer", "stand"), ("standing_button", "button")):
                probe(task + "_ppo", "probe_izat_train_resume.py", ["--task", task,
                      "--references", reference_dirs[kind],
                      "--output", phase / (task + "_ppo"), "--device", "cuda:0"], gpu=True, kit=True)
        elif args.phase == "data":
            if args.conversion_python is None:
                raise ValueError("--conversion-python is required")
            probe("writer", "probe_contributed_recording.py", ["--output", phase / "writer"])
            run("conversion", [args.conversion_python, probes / "probe_izat_export.py",
                               "--output", phase / "conversion"])
        elif args.phase == "groot":
            if args.groot_python is None or args.base_model is None:
                raise ValueError("--groot-python and --base-model are required")
            dataset = output / "data/conversion/lerobot"
            run("train", [args.groot_python, probes / "probe_izat_native_train.py",
                           "--dataset", dataset, "--base-model", args.base_model,
                           "--output", phase / "train"], gpu=True, timeout=1800)
            if report["checks"][-1].get("passed"):
                run("serve", [args.groot_python, probes / "probe_izat_native_serve.py",
                              "--dataset", dataset, "--model", phase / "train/student",
                              "--port", "15871", "--output", phase / "serve"], gpu=True)
        elif args.phase == "groot_resume":
            if args.groot_python is None or args.base_model is None:
                raise ValueError("--groot-python and --base-model are required")
            for step in ("initial", "resume"):
                run(step, [args.groot_python, probes / "probe_gr00t_train_resume.py",
                           "--checkpoint", args.base_model, "--dataset", output / "data/conversion/lerobot",
                           "--output", phase / "lifecycle", "--phase", step, "--absolute-actions"],
                    gpu=True, timeout=1800)
                if not report["checks"][-1].get("passed"):
                    break
        report["completed"] = bool(report["checks"]) and all(row.get("passed") for row in report["checks"])
    except Exception:
        report["error"] = traceback.format_exc()
    finally:
        if reserved:
            subprocess.run([*slots, "release", "--owner", owner, "--gpu", str(args.gpu)], check=True)
        report["finished"] = time.time()
        save()
    return 0 if report["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
