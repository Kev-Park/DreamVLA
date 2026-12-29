from isaaclab_tasks.utils.motion_lib.motion_lib_base import MotionLibBase
class MotionLibRobot(MotionLibBase):
    def __new__(cls, num_envs, device, motion_file):
        from pathlib import Path
        import json
        manifest = Path(motion_file) / "manifest.json"
        doc=json.loads(manifest.read_text()) if manifest.is_file() else {}
        # Review status is not a file-format discriminator. Pending candidates
        # still use explicit NPZ trajectories; the loader validates all six.
        explicit=(doc.get('schema_version')==1 and doc.get('source_rate_hz')==30
                  and doc.get('simulation_control_rate_hz')==50 and isinstance(doc.get('clips'),list)
                  and all(str(c.get('reference','')).endswith('.npz') for c in doc['clips']))
        if explicit:
            from .reconstruction import ReconstructionMotionLib
            return ReconstructionMotionLib(num_envs, device, motion_file)
        return super().__new__(cls)

    def __init__(self, num_envs, device, motion_file):
        super().__init__(motion_file = motion_file, num_envs = num_envs, device = device)
        return
