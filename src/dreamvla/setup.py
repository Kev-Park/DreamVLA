"""One setup operation for all maintained DreamVLA runtime profiles."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from . import environments
from .project import repository_root
from . import toolchain


def plan(prefix, *, root=None, asset_root=None):
    root = Path(root).resolve() if root else repository_root()
    prefix = Path(prefix).expanduser().resolve()
    if prefix.exists() or prefix.is_symlink():
        raise ValueError(f"Setup destination already exists: {prefix}")
    if root.is_relative_to(prefix):
        raise ValueError("Setup destination contains the source checkout")
    data = environments.catalog()
    # Check all local sources before any downloads or environment creation.
    for spec in data["profiles"].values():
        for relative in [*spec["local_packages"], "."]:
            path = root / relative
            if not any((path / name).is_file() for name in ("pyproject.toml", "setup.py")):
                raise FileNotFoundError(f"Missing package source: {path}")
    sources = {name: str(prefix / "sources" / name) for name in data["sources"]}
    commands = []
    for name, spec in data["sources"].items():
        commands.extend([
            ["git", "clone", "--no-checkout", spec["repository"], sources[name]],
            ["git", "-C", sources[name], "checkout", "--detach", spec["commit"]],
        ])
    return {
        "schema_version": 1,
        "prefix": str(prefix),
        "source_checkout": str(root),
        "dreamvla_revision": environments.git_revision(root),
        "asset_root": str(Path(asset_root).expanduser().resolve()) if asset_root else None,
        "dependency_checkouts": sources,
        "cuda_toolchain": str(prefix / "toolchains" / ("cuda-" + toolchain.RELEASE)),
        "source_revisions": {name: spec["commit"] for name, spec in data["sources"].items()},
        "source_commands": commands,
        "profiles": {
            name: {"prefix": str(prefix / "envs" / name),
                   "lock_sha256": hashlib.sha256(
                       environments.lock_path(name).read_bytes()).hexdigest()}
            for name in data["profiles"]
        },
        "scope": "All captured software profiles; assets/weights and runtime qualification are separate.",
    }


def _verify(proposal):
    root = proposal["source_checkout"]
    if environments.git_revision(root) != proposal["dreamvla_revision"]:
        raise ValueError("DreamVLA source changed after planning")
    dirty = subprocess.check_output(
        ["git", "-C", root, "status", "--porcelain", "--untracked-files=no"],
        text=True, timeout=15,
    ).strip()
    if dirty:
        raise ValueError("Commit tracked edits before installing the workspace")
    data = environments.catalog()
    if proposal["source_revisions"] != {n: s["commit"] for n, s in data["sources"].items()}:
        raise ValueError("Dependency source pins changed after planning")
    for name, spec in proposal["profiles"].items():
        current = hashlib.sha256(environments.lock_path(name).read_bytes()).hexdigest()
        if current != spec["lock_sha256"]:
            raise ValueError(f"Profile lock changed after planning: {name}")


def create(proposal):
    # Validate host requirements before cloning or writing a partial workspace.
    environments.check_creation_host()
    _verify(proposal)
    prefix = Path(proposal["prefix"])
    prefix.mkdir(parents=True, exist_ok=False)
    receipt = {**proposal, "started": time.time(), "completed": False,
               "completed_profiles": []}
    receipt_path = prefix / "dreamvla_workspace.json"

    def save():
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")

    save()
    try:
        (prefix / "sources").mkdir()
        for command in proposal["source_commands"]:
            subprocess.run(command, check=True)
        for name, spec in proposal["profiles"].items():
            _verify(proposal)
            single = environments.plan(
                name, spec["prefix"], root=proposal["source_checkout"],
                sources=proposal["dependency_checkouts"],
            )
            environments.create(single)
            receipt["completed_profiles"].append(name)
            save()
        subprocess.run([
            str(Path(proposal["profiles"]["simulation"]["prefix"]) / "bin/python"),
            str(Path(proposal["source_checkout"]) / "src/dreamvla/toolchain.py"),
            "--prefix", proposal["cuda_toolchain"],
        ], check=True)
        receipt["completed"] = True
    finally:
        receipt["finished"] = time.time()
        save()


def run(prefix, profile, arguments):
    prefix = Path(prefix).expanduser().resolve()
    receipt = json.loads((prefix / "dreamvla_workspace.json").read_text())
    if not receipt["completed"]:
        raise ValueError("Workspace installation is incomplete; see its receipt")
    if profile not in receipt["profiles"]:
        raise ValueError(f"Unknown runtime {profile!r}")
    python = Path(receipt["profiles"][profile]["prefix"]) / "bin/python"
    if not python.is_file():
        raise FileNotFoundError(f"Missing installed interpreter: {python}")
    if not arguments:
        raise ValueError("Supply Python arguments after the runtime name, e.g. -m dreamvla --help")
    env = dict(os.environ, DREAMVLA_ROOT=receipt["source_checkout"])
    if profile == "groot" and receipt.get("cuda_toolchain"):
        env["CUDA_HOME"] = receipt["cuda_toolchain"]
        env["PATH"] = str(Path(receipt["cuda_toolchain"]) / "bin") + os.pathsep + env.get("PATH", "")
    for name, keys in {
        "sonic": ("DREAMVLA_SONIC_REPO", "GR00T_WHOLEBODYCONTROL_DIR"),
        "groot": ("DREAMVLA_GROOT_REPO", "ISAAC_GROOT_DIR"),
    }.items():
        for key in keys:
            env[key] = receipt["dependency_checkouts"][name]
    if receipt["asset_root"]:
        env["DREAMVLA_ASSET_ROOT"] = receipt["asset_root"]
    return subprocess.run([str(python), *arguments], env=env).returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "create"):
        p = commands.add_parser(name)
        p.add_argument("--prefix", required=True, type=Path)
        p.add_argument("--root", type=Path)
        p.add_argument("--asset-root", type=Path)
    p = commands.add_parser("run")
    p.add_argument("--prefix", required=True, type=Path)
    p.add_argument("profile", choices=environments.catalog()["profiles"])
    p.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
            return run(args.prefix, args.profile, arguments)
        proposal = plan(args.prefix, root=args.root, asset_root=args.asset_root)
        if args.command == "create":
            create(proposal)
        else:
            print(json.dumps(proposal, indent=2))
        return 0
    except (ValueError, FileNotFoundError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
