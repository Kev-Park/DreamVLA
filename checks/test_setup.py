"""Setup plans are complete and failures preserve inspectable partial state."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dreamvla import setup


def proposal(tmp_path):
    return setup.plan(tmp_path / "workspace", root=ROOT)


def test_single_setup_includes_all_captured_runtimes_and_pinned_sources(tmp_path):
    result = proposal(tmp_path)
    assert set(result["profiles"]) == {"simulation", "groot", "conversion"}
    assert not Path(result["prefix"]).exists()
    for name, revision in result["source_revisions"].items():
        assert ["git", "-C", result["dependency_checkouts"][name],
                "checkout", "--detach", revision] in result["source_commands"]
    with pytest.raises(ValueError, match="already exists"):
        setup.plan(tmp_path, root=ROOT)
    with pytest.raises(ValueError):
        setup.plan(ROOT.parent / "..", root=ROOT)


def prepare_fake_install(monkeypatch):
    monkeypatch.setattr(setup.environments, "check_creation_host", lambda: None)
    monkeypatch.setattr(setup, "_verify", lambda proposal: None)
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda command, **kw: calls.append(command))
    monkeypatch.setattr(setup.environments, "plan",
                        lambda name, prefix, **kw: {"profile": name, "prefix": prefix})
    return calls


def test_setup_creates_every_profile_and_writes_completion_receipt(tmp_path, monkeypatch):
    result = proposal(tmp_path)
    calls = prepare_fake_install(monkeypatch)
    created = []
    monkeypatch.setattr(setup.environments, "create", lambda single: created.append(single["profile"]))
    setup.create(result)
    receipt = json.loads((Path(result["prefix"]) / "dreamvla_workspace.json").read_text())
    assert receipt["completed"]
    assert receipt["completed_profiles"] == created == list(result["profiles"])
    assert calls[:-1] == result["source_commands"]
    assert calls[-1] == [
        str(Path(result["profiles"]["simulation"]["prefix"]) / "bin/python"),
        str(ROOT / "src/dreamvla/toolchain.py"), "--prefix", result["cuda_toolchain"],
    ]


def test_compiler_install_failure_never_reports_a_complete_workspace(tmp_path, monkeypatch):
    result = proposal(tmp_path)
    prepare_fake_install(monkeypatch)
    monkeypatch.setattr(setup.environments, "create", lambda single: None)

    def run(command, **kwargs):
        if "--prefix" in command:
            raise RuntimeError("compiler checksum mismatch")

    monkeypatch.setattr(setup.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        setup.create(result)
    receipt = json.loads((Path(result["prefix"]) / "dreamvla_workspace.json").read_text())
    assert not receipt["completed"] and "finished" in receipt
    assert set(receipt["completed_profiles"]) == {"simulation", "groot", "conversion"}


def test_failed_install_keeps_sources_and_records_only_finished_profiles(tmp_path, monkeypatch):
    result = proposal(tmp_path)
    prepare_fake_install(monkeypatch)
    def create(single):
        if single["profile"] == "groot":
            raise RuntimeError("download failed")
    monkeypatch.setattr(setup.environments, "create", create)
    with pytest.raises(RuntimeError, match="download failed"):
        setup.create(result)
    prefix = Path(result["prefix"])
    receipt = json.loads((prefix / "dreamvla_workspace.json").read_text())
    assert not receipt["completed"]
    assert receipt["completed_profiles"] == ["simulation"]
    assert (prefix / "sources").is_dir()
    with pytest.raises(ValueError, match="already exists"):
        setup.plan(prefix, root=ROOT)


def test_changed_source_is_rejected_before_workspace_mutation(tmp_path, monkeypatch):
    result = proposal(tmp_path)
    monkeypatch.setattr(setup.environments, "check_creation_host", lambda: None)
    monkeypatch.setattr(setup.environments, "git_revision", lambda root: "changed")
    with pytest.raises(ValueError, match="changed"):
        setup.create(result)
    assert not Path(result["prefix"]).exists()


def test_runtime_dispatch_sets_paths_and_uses_selected_interpreter(tmp_path, monkeypatch):
    result = proposal(tmp_path)
    prefix = Path(result["prefix"])
    prefix.mkdir()
    result.update(completed=True)
    (prefix / "dreamvla_workspace.json").write_text(json.dumps(result))
    python = Path(result["profiles"]["groot"]["prefix"]) / "bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    calls = []
    def run(command, **kwargs):
        calls.append((command, kwargs["env"]))
        return SimpleNamespace(returncode=23)
    monkeypatch.setattr(setup.subprocess, "run", run)
    assert setup.run(prefix, "groot", ["-m", "dreamvla", "--help"]) == 23
    command, env = calls[0]
    assert command == [str(python), "-m", "dreamvla", "--help"]
    assert env["ISAAC_GROOT_DIR"] == result["dependency_checkouts"]["groot"]
    assert env["GR00T_WHOLEBODYCONTROL_DIR"] == result["dependency_checkouts"]["sonic"]
    assert env["CUDA_HOME"] == result["cuda_toolchain"]
    assert env["PATH"].split(setup.os.pathsep)[0] == str(Path(result["cuda_toolchain"]) / "bin")
