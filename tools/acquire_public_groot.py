"""Acquire the official GR00T base and backbone into a new external directory."""

import argparse
import json
from pathlib import Path
import time
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groot-revision", default="main")
    parser.add_argument("--backbone-revision", default="main")
    parser.add_argument("--anonymous", action="store_true", help="Test acquisition without cached HF authentication")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"started": time.time(), "completed": False, "models": [],
              "authentication_mode": "anonymous" if args.anonymous else "standard Hugging Face login/cache",
              "scope": "Official pretrained models, not task-finetuned policies"}
    try:
        from huggingface_hub import HfApi, snapshot_download

        for name, revision, local in [
            ("nvidia/GR00T-N1.7-3B", args.groot_revision, output / "base"),
            ("nvidia/Cosmos-Reason2-2B", args.backbone_revision, None),
        ]:
            token = False if args.anonymous else None
            info = HfApi().model_info(name, revision=revision, token=token)
            row = {"repository": name, "requested_revision": revision, "revision": info.sha,
                   "gated": info.gated, "started": time.time()}
            report["models"].append(row)
            path = snapshot_download(
                name, revision=info.sha, token=token, local_dir=local,
                allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model",
                                "processor/**", "experiment_cfg/*.yaml", "LICENSE", "NOTICE"],
                max_workers=2,
            )
            row.update(path=str(path), seconds=time.time() - row["started"])
        base = output / "base"
        if not (base / "config.json").is_file() or not list(base.glob("*.safetensors")):
            raise RuntimeError("The downloaded base does not have the expected root checkpoint layout")
        report["completed"] = True
    except Exception:
        report["error"] = traceback.format_exc()
        raise
    finally:
        report["finished"] = time.time()
        (output / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
