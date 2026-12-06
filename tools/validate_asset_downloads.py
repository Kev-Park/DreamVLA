"""Rehearse public asset acquisition into a new directory without launching Isaac."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ASSET_PATHS = [
    "Training/assets",
    "Sim2Real/resources",
    "Training/HumanoidVerse/humanoidverse/data/robots",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="DreamVLA commit to acquire assets from")
    args = parser.parse_args()
    prefix = args.prefix.expanduser().resolve()
    prefix.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN",
                 "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        env.pop(name, None)
    env.update(
        HF_HOME=str(prefix / "hf"), HF_HUB_CACHE=str(prefix / "hf/hub"),
        HUGGINGFACE_HUB_CACHE=str(prefix / "hf/hub"),
        XDG_CACHE_HOME=str(prefix / "cache"), GIT_LFS_SKIP_SMUDGE="1",
        GIT_TERMINAL_PROMPT="0", CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        HF_HUB_DISABLE_TELEMETRY="1", HF_XET_NUM_CONCURRENT_RANGE_GETS="2",
    )
    report = {"started": time.time(), "completed": False, "stages": [],
              "scope": "Public SONIC default plus tracked robot/scene assets; no GPU or model execution",
              "fresh_cache": True, "hf_token_supplied": False}

    def save():
        target = prefix / "receipt.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(target)

    def run(name, command, cwd=None):
        entry = {"name": name, "command": command, "started": time.time()}
        report["stages"].append(entry)
        save()
        with (prefix / (name + ".log")).open("w") as log:
            result = subprocess.run(command, cwd=cwd, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=1800)
        entry.update(returncode=result.returncode, seconds=time.time() - entry["started"])
        save()
        if result.returncode:
            raise RuntimeError(f"{name} failed; see {name}.log")

    save()
    try:
        root = Path(__file__).resolve().parents[1]
        catalog = json.loads((root / "src/dreamvla/environments/profiles.json").read_text())
        sonic = prefix / "sonic-source"
        run("clone_sonic", ["git", "clone", "--filter=blob:none", "--no-checkout",
                            catalog["sources"]["sonic"]["repository"], str(sonic)])
        run("checkout_sonic", ["git", "checkout", "--detach",
                               catalog["sources"]["sonic"]["commit"]], sonic)
        run("download_sonic", [sys.executable, str(sonic / "download_from_hf.py"),
                               "--output-dir", str(prefix / "sonic-models")])
        source = prefix / "dreamvla-assets-source"
        run("init_assets", ["git", "init", str(source)])
        run("remote_assets", ["git", "remote", "add", "origin",
                              "https://github.com/Kev-Park/DreamVLA.git"], source)
        # LFS 3.0 enumerates blob sizes; a blobless clone causes per-object fetches.
        run("fetch_assets", ["git", "fetch", "--depth=1", "origin", args.revision], source)
        run("select_assets", ["git", "sparse-checkout", "set", *ASSET_PATHS], source)
        run("checkout_assets", ["git", "checkout", "--detach", "FETCH_HEAD"], source)
        run("lfs_assets", ["git", "-c", "lfs.concurrenttransfers=2", "lfs", "pull",
                           "--include=" + ",".join(p + "/**" for p in ASSET_PATHS),
                           "--exclude="], source)
        rows = []
        for base in [prefix / "sonic-models", *(source / p for p in ASSET_PATHS)]:
            for path in sorted(base.rglob("*")):
                if not path.is_file() or ".cache" in path.relative_to(base).parts:
                    continue
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    first = stream.read(1024 * 1024)
                    if first.startswith(b"version https://git-lfs.github.com/spec/"):
                        raise RuntimeError(f"Unresolved LFS pointer: {path}")
                    digest.update(first)
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                rows.append({"path": str(path.relative_to(prefix)),
                             "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
        report.update(completed=True, files=rows,
                      file_bytes=sum(row["bytes"] for row in rows), file_count=len(rows))
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        report["finished"] = time.time()
        save()


if __name__ == "__main__":
    main()
