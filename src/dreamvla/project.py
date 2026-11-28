"""Find the full source/assets checkout without importing a simulator package."""

import os
from pathlib import Path


def repository_root():
    override = os.environ.get("DREAMVLA_ROOT")
    if override:
        candidates = [Path(override).expanduser().resolve()]
    else:
        candidates = [*Path(__file__).resolve().parents, Path.cwd(), *Path.cwd().parents]
    for candidate in candidates:
        if (candidate / "Training/source/isaaclab_tasks").is_dir() and (
            candidate / "contrib/drawer_button"
        ).is_dir():
            return candidate
    raise FileNotFoundError(
        "The full DreamVLA checkout is required for simulator tasks and assets. "
        "Set DREAMVLA_ROOT to it; the lightweight wheel does not bundle Isaac or assets."
    )
