from isaaclab_tasks.utils.motion_lib.motion_lib_base import MotionLibBase
class MotionLibRobot(MotionLibBase):
    def __new__(cls, num_envs, device, motion_file):
        from pathlib import Path
        import json
        manifest = Path(motion_file) / "manifest.json"
        if manifest.is_file() and json.loads(manifest.read_text()).get("status") == "reference_preparation_only":
            from .reconstruction import ReconstructionMotionLib
            return ReconstructionMotionLib(num_envs, device, motion_file)
        return super().__new__(cls)

    def __init__(self, num_envs, device, motion_file):
        super().__init__(motion_file = motion_file, num_envs = num_envs, device = device)
        return
