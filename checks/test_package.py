"""Release boundaries: wheels and environment plans must work without Isaac/Torch."""

import json
import os
from pathlib import Path
import subprocess
import sys
import venv
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dreamvla import environments
from dreamvla.project import repository_root


def test_profiles_preserve_incompatible_stacks():
    data = environments.catalog()
    assert data["profiles"]["simulation"]["versions"]["torch"] == "2.11.0+cu128"
    assert data["profiles"]["groot"]["versions"]["torch"] == "2.7.1+cu128"
    assert data["profiles"]["conversion"]["versions"]["torch"] == "2.6.0+cpu"
    assert data["sources"]["sonic"]["commit"].startswith("81c7a50")
    for name in data["profiles"]:
        text = environments.lock_path(name).read_text()
        assert "file:///" not in text and "sastrygrp" not in text
        assert "gear_sonic==" not in text  # pinned source, not unrelated PyPI name


def test_plan_checks_source_before_any_install(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="--sonic-source"):
        environments.plan("simulation", tmp_path / "new", root=ROOT)
    with pytest.raises(ValueError, match="already exists"):
        environments.plan("simulation", tmp_path, root=ROOT)
    with pytest.raises(ValueError, match="already exists"):
        environments.plan("simulation", ROOT, root=ROOT)
    source = tmp_path / "sonic"
    (source / "gear_sonic").mkdir(parents=True)
    (source / "gear_sonic/pyproject.toml").write_text("[project]\nname='fixture'\n")
    monkeypatch.setattr(environments, "git_revision", lambda path: "wrong")
    with pytest.raises(ValueError, match="requires"):
        environments.plan("simulation", tmp_path / "new", root=ROOT, sources={"sonic": source})
    monkeypatch.setattr(environments, "git_revision", lambda path: environments.catalog()["sources"]["sonic"]["commit"])
    monkeypatch.setattr(environments.subprocess, "check_output", lambda *a, **k: "")
    proposal = environments.plan("simulation", tmp_path / "new", root=ROOT, sources={"sonic": source})
    assert proposal["commands"][0][:2] == ["uv", "venv"]
    assert "--no-deps" in proposal["commands"][1]
    assert not any("Isaac-GR00T" in part for cmd in proposal["commands"] for part in cmd)
    assert not (tmp_path / "new").exists()  # planning is read-only


def test_groot_lock_selects_captured_torchcodec_build():
    # A bare == pin admitted the CUDA-index local version and broke fresh setup.
    text = environments.lock_path("groot").read_text()
    requirement = next(line for line in text.splitlines() if line.startswith("torchcodec "))
    assert "torchcodec-0.4.0-cp310-cp310-manylinux_2_28_x86_64.whl#sha256=" in requirement
    assert environments.catalog()["profiles"]["groot"]["versions"]["torchcodec"] == "0.4.0"


def test_groot_profile_includes_its_declared_training_dependency():
    profile = environments.catalog()["profiles"]["groot"]
    assert profile["versions"]["deepspeed"] == "0.17.6"
    assert "deepspeed==0.17.6" in environments.lock_path("groot").read_text().splitlines()
    assert any(item["package"] == "deepspeed" for item in profile["amendments"])


def test_wrong_root_is_not_silently_replaced(tmp_path, monkeypatch):
    monkeypatch.setenv("DREAMVLA_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="full DreamVLA checkout"):
        repository_root()


def test_check_reports_version_drift(monkeypatch):
    monkeypatch.setattr(environments.platform, "system", lambda: "Linux")
    monkeypatch.setattr(environments.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(environments.platform, "python_version_tuple", lambda: ("3", "12", "13"))
    monkeypatch.setattr(environments.platform, "libc_ver", lambda: ("glibc", "2.35"))
    versions = environments.catalog()["profiles"]["simulation"]["versions"]
    monkeypatch.setattr(environments.metadata, "version", versions.__getitem__)
    assert environments.inspect("simulation")["ok"]
    monkeypatch.setattr(environments.metadata, "version", lambda name: "wrong")
    assert "torch" in environments.inspect("simulation")["mismatched"]


def test_wheel_install_has_both_contributions_and_light_cli(tmp_path):
    output = tmp_path / "wheels"
    subprocess.run([sys.executable, "-m", "build", "--wheel", "--no-isolation",
                    "--outdir", str(output), str(ROOT)], check=True, capture_output=True, text=True)
    wheel = next(output.glob("dreamvla-*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert "dreamvla_drawer_button/rollout.py" in names
        assert "vla_sonic/token_adapter_wrapper.py" in names
        assert "dreamvla/environments/simulation.lock" in names
        assert "dreamvla/setup.py" in names
        for task in ("pick", "walk_pick", "drawer", "button"):
            assert f"dreamvla/tasks/{task}/__init__.py" in names
        assert not any(name.lower().endswith((
            ".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".engine", ".pkl", ".usd"
        )) for name in names)
    prefix = tmp_path / "clean"
    venv.EnvBuilder(with_pip=False).create(prefix)
    python = prefix / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run([sys.executable, "-m", "pip", "--python", str(python), "install",
                    "--no-index", "--no-deps", str(wheel)], check=True, capture_output=True, text=True)
    env = dict(os.environ, DREAMVLA_ROOT=str(ROOT))
    env.pop("PYTHONPATH", None)
    r = subprocess.run([str(python), "-m", "dreamvla", "env", "list"], cwd=tmp_path,
                       env=env, check=True, capture_output=True, text=True)
    assert set(json.loads(r.stdout)) == {"simulation", "groot", "conversion"}
    r = subprocess.run([str(python), "-m", "dreamvla", "task", "list"],
                       cwd=tmp_path, env=env, check=True, capture_output=True, text=True)
    assert json.loads(r.stdout) == ["pick", "walk_pick", "drawer", "button"]
    subprocess.run([str(python), "-m", "dreamvla", "setup", "--help"],
                   cwd=tmp_path, env=env, check=True, capture_output=True, text=True)
    r = subprocess.run([str(python), "-m", "dreamvla", "drawer-button", "--help"],
                       cwd=tmp_path, env=env, check=True, capture_output=True, text=True)
    assert "train-ppo" in r.stdout and "serve" in r.stdout
    script = """import importlib.util,pathlib,runpy,sys
assert importlib.util.find_spec('torch') is None
assert importlib.util.find_spec('isaacsim') is None
assert importlib.util.find_spec('dreamvla_drawer_button.rollout') is not None
spec=importlib.util.find_spec('vla_sonic')
paths=runpy.run_path(str(pathlib.Path(spec.origin).parent/'repo_paths.py'))
assert paths['REPO_ROOT'].resolve()==pathlib.Path(sys.argv[1]).resolve()
import dreamvla_drawer_button.paths as p
assert p.REPOSITORY_ROOT.resolve()==pathlib.Path(sys.argv[1]).resolve()
"""
    subprocess.run([str(python), "-c", script, str(ROOT)], cwd=tmp_path, env=env,
                   check=True, capture_output=True, text=True)
