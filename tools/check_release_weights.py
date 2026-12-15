"""Reject model-weight filenames in the Git index or reachable history."""

import argparse
import json
from pathlib import Path
import subprocess


WEIGHT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".engine", ".jit", ".torchscript", ".trt", ".tflite"}


def is_weight(path):
    name = Path(path).name.lower()
    return (Path(path).suffix.lower() in WEIGHT_SUFFIXES
            or (name.endswith(".bin") and name.startswith(("pytorch_model", "model-", "adapter_model"))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true", help="Also inspect reachable Git object paths.")
    parser.add_argument("--repository", type=Path, help="Inspect another checkout or bare publication mirror.")
    args = parser.parse_args(argv)
    root = args.repository.resolve() if args.repository else Path(__file__).resolve().parents[1]
    bare = subprocess.check_output(["git", "rev-parse", "--is-bare-repository"], cwd=root, text=True).strip() == "true"
    tracked = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "-z", "HEAD"] if bare else ["git", "ls-files", "-z"], cwd=root
    ).decode("utf-8").split("\0")
    result = {"tracked_weight_paths": sorted(p for p in tracked if is_weight(p))}
    if args.history:
        objects = subprocess.check_output(
            ["git", "rev-list", "--objects", "--all"], cwd=root, text=True
        )
        result["historical_weight_objects"] = [
            line for line in objects.splitlines()
            if " " in line and is_weight(line.split(" ", 1)[1])
        ]
    result["scope"] = (
        "Filename check only; does not inspect renamed blobs, LFS payloads, "
        "submodules, external repositories or release attachments."
    )
    print(json.dumps(result, indent=2))
    return int(bool(result["tracked_weight_paths"] or result.get("historical_weight_objects")))


if __name__ == "__main__":
    raise SystemExit(main())
