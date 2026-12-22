"""Publication boundaries must reject weights and executable private defaults."""
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_weight_gate_recognizes_export_formats_without_rejecting_robot_assets():
    tool = load_tool("check_release_weights")
    for name in ["nested/policy.PT", "model.safetensors", "decoder.onnx",
                 "engine.trt", "pytorch_model-00001-of-00002.bin", "adapter_model.bin"]:
        assert tool.is_weight(name)
    for name in ["robot.usd", "motion.pkl", "statistics.json", "arbitrary.bin"]:
        assert not tool.is_weight(name)


def test_private_runtime_defaults_fail_but_documented_inputs_and_public_layout_pass(tmp_path, monkeypatch, capsys):
    tool = load_tool("check_release_paths")
    path = tmp_path / "src/entry.py"
    path.parent.mkdir()
    path.write_text('MODEL = "/home/researcher/private/checkpoint-123"\n')
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool.subprocess, "check_output", lambda *args, **kwargs: b"src/entry.py\0")
    assert tool.main() == 1
    assert json.loads(capsys.readouterr().out)["private_model_paths"][0]["line"] == 1
    path.write_text('"""Example: /home/example/model.pt"""\nMODEL = assets("policy/release/model_decoder.onnx")\n')
    assert tool.main() == 0
    assert json.loads(capsys.readouterr().out)["private_model_paths"] == []


def test_unparseable_runtime_source_cannot_silently_pass_the_path_audit(tmp_path, monkeypatch, capsys):
    tool = load_tool("check_release_paths")
    path = tmp_path / "src/broken.py"
    path.parent.mkdir()
    path.write_text('MODEL = (\n')
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool.subprocess, "check_output", lambda *args, **kwargs: b"src/broken.py\0")
    assert tool.main() == 1
    assert json.loads(capsys.readouterr().out)["parse_failures"]


def test_public_download_url_is_not_mistaken_for_a_windows_drive(tmp_path, monkeypatch, capsys):
    tool = load_tool("check_release_paths")
    path = tmp_path / "cluster/download.sh"
    path.parent.mkdir()
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool.subprocess, "check_output", lambda *args, **kwargs: b"cluster/download.sh\0")
    path.write_text("curl https://example.org/model.pth -o data/model.pth\n")
    assert tool.main() == 0
    assert json.loads(capsys.readouterr().out)["private_model_paths"] == []
    for private in ["C:/private/model.pth", r"D:\private\model.pth", "/home/researcher/model.pth"]:
        path.write_text(f'cp "{private}" data/model.pth\n')
        assert tool.main() == 1
        assert json.loads(capsys.readouterr().out)["private_model_paths"]
