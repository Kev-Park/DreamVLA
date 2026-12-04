"""Public task API must remain simulator-free and preserve implementation identity."""
import ast
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dreamvla.tasks import catalog


def test_task_listing_does_not_load_runtime():
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    code = """import json,sys
from dreamvla.tasks import catalog
from dreamvla.tasks import pick,walk_pick,drawer,button
assert not any(n in sys.modules for n in ('torch','gymnasium','isaacsim','isaaclab_tasks'))
print(json.dumps([s.describe() for s in catalog().values()]))
"""
    result = subprocess.run([sys.executable, "-c", code], env=env,
                            check=True, capture_output=True, text=True)
    assert len(json.loads(result.stdout)) == 4


def test_config_loader_preserves_original_object(monkeypatch):
    module = importlib.import_module("dreamvla.tasks.catalog")
    for task in catalog().values():
        for cameras in (False, True):
            entry = task.camera_config_entry_point if cameras else task.config_entry_point
            path, name = entry.split(":")
            original = type(name, (), {})
            calls = []
            def load(requested):
                calls.append(requested)
                return SimpleNamespace(**{name: original})
            monkeypatch.setattr(module, "import_module", load)
            assert task.load_config_class(cameras=cameras) is original
            assert calls == [path]


def test_entry_points_exist_in_implementation_sources():
    """Catch typos against actual source without initializing Kit."""
    def source_path(module):
        if module.startswith("isaaclab_tasks."):
            return ROOT / "Training/source/isaaclab_tasks" / (module.replace(".", "/") + ".py")
        return ROOT / "contrib/drawer_button" / (module.replace(".", "/") + ".py")
    for task in catalog().values():
        for entry in (task.config_entry_point, task.camera_config_entry_point,
                      task.runner_entry_point):
            module, name = entry.split(":")
            tree = ast.parse(source_path(module).read_text(encoding="utf-8"))
            assert any(isinstance(node, ast.ClassDef) and node.name == name
                       for node in tree.body), entry
        if task.registration_function:
            tree = ast.parse(source_path(task.registration_module).read_text(encoding="utf-8"))
            assignments = {node.targets[0].id: ast.literal_eval(node.value)
                           for node in tree.body if isinstance(node, ast.Assign)
                           and isinstance(node.targets[0], ast.Name)
                           and node.targets[0].id == "TASK"}
            assert assignments["TASK"] == task.env_id
    # Walking remains a distinct recipe using the same underlying environment.
    assert catalog()["pick"].config_entry_point == catalog()["walk_pick"].config_entry_point
