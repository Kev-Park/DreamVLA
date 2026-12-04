"""Explicit task contracts over the existing manager-based implementations."""
from dataclasses import asdict, dataclass
from importlib import import_module


@dataclass(frozen=True)
class TaskSpec:
    name: str
    env_id: str
    camera_env_id: str
    config_entry_point: str
    camera_config_entry_point: str
    runner_entry_point: str
    registration_module: str
    registration_function: str | None
    implementation_family: str
    horizon: str

    def describe(self):
        return asdict(self)

    def load_config_class(self, *, cameras=False):
        """Return the original class, without subclassing or changing defaults.

        Call only after Isaac AppLauncher has initialized the runtime.
        Reference pools and study-specific overrides remain the caller's recipe.
        """
        path = self.camera_config_entry_point if cameras else self.config_entry_point
        module, attribute = path.split(":")
        return getattr(import_module(module), attribute)

    def register(self):
        """Register existing IDs after AppLauncher; never replace a Gym spec."""
        module = import_module(self.registration_module)
        if self.registration_function is not None:
            getattr(module, self.registration_function)()


_G1 = "isaaclab_tasks.manager_based.interactive_motion_tracking.g1"
_PICK = f"{_G1}.motion_tracking_pick_env"
_DRAWER = "dreamvla_drawer_button.isaac.sonic_dreamvla_experiment"
_BUTTON = "dreamvla_drawer_button.isaac.motion_tracking_button_press_standing_sonic_env"


def _pick(name):
    return TaskSpec(
        name=name,
        env_id="Isaac-Motion-Tracking-Pick-HOI-v0",
        camera_env_id="Isaac-Motion-Tracking-Pick-Cam-HOI-v0",
        config_entry_point=f"{_PICK}:G1PickHOIEnvCfg",
        camera_config_entry_point=f"{_PICK}:G1PickCamHOIEnvCfg",
        runner_entry_point=f"{_G1}.agents.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
        registration_module=_G1,
        registration_function=None,
        implementation_family="reference-tracking-pick",
        horizon="Reference/study controlled; preserve the selected recipe.",
    )


def catalog():
    """Return a fresh mapping; no Torch, Gym, Kit or task modules are imported.

    These are public task-family entry points, not a catalog of every historical
    action variant or a claim that one default reproduces every checkpoint.
    """
    return {
        "pick": _pick("pick"),
        "walk_pick": _pick("walk_pick"),
        "drawer": TaskSpec(
            name="drawer",
            env_id="DreamVLA-DrawerButton-Open-Drawer-SONIC-NVIDIA-Mul-Free-FSQ-v0",
            camera_env_id="DreamVLA-DrawerButton-Open-Drawer-SONIC-NVIDIA-Mul-Free-FSQ-v0",
            config_entry_point=f"{_DRAWER}:G1DreamVlaStyleEnvCfg",
            camera_config_entry_point=f"{_DRAWER}:G1DreamVlaStyleEnvCfg",
            runner_entry_point=f"{_DRAWER}:G1DreamVlaStylePPORunnerCfg",
            registration_module=_DRAWER,
            registration_function="register_task",
            implementation_family="drawer-button-sonic",
            horizon="10 seconds in the contributed task; unchanged.",
        ),
        "button": TaskSpec(
            name="button",
            env_id="DreamVLA-DrawerButton-Button-Press-Standing-SONIC-v0",
            camera_env_id="DreamVLA-DrawerButton-Button-Press-Standing-SONIC-v0",
            config_entry_point=f"{_BUTTON}:G1ButtonPressStandingSonicEnvCfg",
            camera_config_entry_point=f"{_BUTTON}:G1ButtonPressStandingSonicEnvCfg",
            runner_entry_point=f"{_BUTTON}:G1ButtonPressStandingPPORunnerCfg",
            registration_module=_BUTTON,
            registration_function="register_task",
            implementation_family="drawer-button-sonic",
            horizon="10 seconds in the contributed task; unchanged.",
        ),
    }


def get_task(name):
    try:
        return catalog()[name]
    except KeyError:
        raise ValueError(f"Unknown task {name!r}; choose from {', '.join(catalog())}") from None
