"""Versioned environments, with no simulator/model imports or package resolution."""

import argparse
import hashlib
from importlib import metadata, resources
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from dreamvla.project import repository_root


def catalog():
    return json.loads(resources.files(__package__).joinpath("profiles.json").read_text())


def lock_path(profile):
    # Profiles are an allowlist; never interpolate arbitrary paths into a command.
    entry = catalog()["profiles"][profile]
    return Path(str(resources.files(__package__).joinpath(entry["lock"])))


def git_revision(path):
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, timeout=15
    ).strip()


def plan(profile, prefix, *, root=None, sources=None):
    data = catalog()
    spec = data["profiles"][profile]
    root = Path(root).resolve() if root else repository_root()
    prefix = Path(prefix).expanduser().resolve()
    if prefix.exists() or prefix.is_symlink():
        raise ValueError(f"Destination already exists; existing environments are never modified: {prefix}")
    # An environment must never contain or replace its own source checkout.
    if prefix == root or root.is_relative_to(prefix):
        raise ValueError("Environment destination contains the source checkout")
    sources = sources or {}
    source_paths = {}
    for name in spec["sources"]:
        if name not in sources:
            raise ValueError(f"Pass --{name}-source pointing to the pinned source checkout")
        path = Path(sources[name]).expanduser().resolve()
        pin = data["sources"][name]
        if prefix == path or path.is_relative_to(prefix):
            raise ValueError("Environment destination contains a dependency source checkout")
        revision = git_revision(path)
        if revision != pin["commit"]:
            raise ValueError(f"{name} requires {pin['commit']}, found {revision}; no checkout was changed")
        dirty = subprocess.check_output(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
            text=True, timeout=15,
        ).strip()
        if dirty:
            raise ValueError(f"{name} has tracked edits; use a clean pinned checkout")
        source_paths[name] = path
    installs = [root / p for p in spec["local_packages"]]
    installs.extend(source_paths[n] / data["sources"][n]["package"] for n in spec["sources"])
    installs.append(root)
    for path in installs:
        if not ((path / "pyproject.toml").is_file() or (path / "setup.py").is_file()):
            raise FileNotFoundError(f"Missing package source: {path}")
    python = prefix / "bin/python"
    commands = [["uv", "venv", "--python", spec["python"], "--managed-python", str(prefix)]]
    command = ["uv", "pip", "install", "--python", str(python), "--no-deps"]
    for index in spec["extra_indexes"]:
        command.extend(["--extra-index-url", index])
    if spec["extra_indexes"]:
        command.extend(["--index-strategy", "unsafe-best-match"])
    command.extend(["-r", str(lock_path(profile))])
    commands.append(command)
    command = ["uv", "pip", "install", "--python", str(python), "--no-deps", "--no-build-isolation"]
    for package in installs:
        command.extend(["--editable", str(package)])
    commands.append(command)
    commands.append([str(python), "-m", "dreamvla", "env", "check", profile])
    return {
        "profile": profile, "prefix": str(prefix), "source_checkout": str(root),
        "dreamvla_revision": git_revision(root),
        "dependency_checkouts": {n: str(p) for n, p in source_paths.items()},
        "source_revisions": {n: data["sources"][n]["commit"] for n in spec["sources"]},
        "lock_sha256": hashlib.sha256(lock_path(profile).read_bytes()).hexdigest(),
        "commands": commands,
    }


def inspect(profile):
    spec = catalog()["profiles"][profile]
    missing, mismatched = {}, {}
    for name, expected in spec["versions"].items():
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            missing[name] = expected
            continue
        if actual != expected:
            mismatched[name] = {"expected": expected, "actual": actual}
    libc, libc_version = platform.libc_ver()
    libc_ok = libc == "glibc" and tuple(map(int, libc_version.split('.')[:2])) >= (2, 35)
    runtime_ok = (platform.system() == "Linux" and platform.machine() == "x86_64"
                  and ".".join(platform.python_version_tuple()[:2]) == spec["python"] and libc_ok)
    return {
        "profile": profile, "python": platform.python_version(), "platform": platform.platform(),
        "captured_python": spec["captured_python"],
        "libc": {"name": libc, "version": libc_version},
        "runtime_matches": runtime_ok, "missing": missing, "mismatched": mismatched,
        "ok": runtime_ok and not missing and not mismatched,
        "scope": "Captured package versions only; not dependency closure, CUDA, asset or task-performance validation",
    }


def check_creation_host():
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Creation supports Linux x86_64 only. Use plan for inspection on other hosts.")
    if shutil.which("uv") is None:
        raise FileNotFoundError("Install uv before creating an environment")
    libc, version = platform.libc_ver()
    if libc != "glibc" or tuple(map(int, version.split('.')[:2])) < (2, 35):
        raise RuntimeError("Profiles require glibc >= 2.35; use a compatible container on older hosts")


def create(proposal):
    check_creation_host()
    prefix = Path(proposal["prefix"])
    if prefix.exists() or prefix.is_symlink():
        raise ValueError("Destination appeared after planning; refusing to modify it")
    def verify_sources():
        expected = {proposal["source_checkout"]: proposal["dreamvla_revision"]}
        expected.update({path: proposal["source_revisions"][name]
                         for name, path in proposal["dependency_checkouts"].items()})
        for path, revision in expected.items():
            if git_revision(path) != revision:
                raise ValueError(f"Source changed after planning: {path}")
            dirty = subprocess.check_output(
                ["git", "-C", path, "status", "--porcelain", "--untracked-files=no"],
                text=True, timeout=15,
            ).strip()
            if dirty:
                raise ValueError(f"Commit tracked edits before recreating an environment: {path}")
    verify_sources()
    env = dict(os.environ, UV_CONCURRENT_DOWNLOADS="2", UV_CONCURRENT_BUILDS="1",
               UV_CONCURRENT_INSTALLS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
    receipt = {**proposal, "started": time.time(), "completed": False}
    try:
        for command in proposal["commands"]:
            if "--editable" in command:
                verify_sources()
            subprocess.run(command, check=True, env=env)
        receipt["completed"] = True
    finally:
        receipt["finished"] = time.time()
        if prefix.is_dir():
            (prefix / "dreamvla_environment_receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    check = sub.add_parser("check")
    check.add_argument("profile", choices=catalog()["profiles"])
    for name in ("plan", "create"):
        p = sub.add_parser(name)
        p.add_argument("profile", choices=catalog()["profiles"])
        p.add_argument("--prefix", required=True, type=Path)
        p.add_argument("--root", type=Path)
        p.add_argument("--sonic-source", type=Path)
        p.add_argument("--groot-source", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            print(json.dumps({k: {"python": v["python"], "purpose": v["purpose"]}
                              for k, v in catalog()["profiles"].items()}, indent=2))
            return 0
        if args.command == "check":
            result = inspect(args.profile)
            print(json.dumps(result, indent=2))
            return 0 if result["ok"] else 1
        proposal = plan(args.profile, args.prefix, root=args.root,
                        sources={k: v for k, v in {"sonic": args.sonic_source, "groot": args.groot_source}.items() if v})
        if args.command == "create":
            create(proposal)
        else:
            print(json.dumps(proposal, indent=2))
        return 0
    except (ValueError, FileNotFoundError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(2, str(error)+"\n")
