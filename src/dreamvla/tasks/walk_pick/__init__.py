"""Public walk_pick task interface; simulation imports are explicit and lazy."""
from ..catalog import get_task

SPEC = get_task("walk_pick")


def load_config_class(*, cameras=False):
    """Call after AppLauncher. Returns the original configuration class."""
    return SPEC.load_config_class(cameras=cameras)


def register():
    """Call after AppLauncher to register the existing Gym task ID."""
    SPEC.register()


__all__ = ["SPEC", "load_config_class", "register"]
