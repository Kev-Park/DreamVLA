"""Robot-level SONIC paths and reset shared by drawer and button tasks."""
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from ..paths import ASSET_ROOT

_SONIC_DECODER = ASSET_ROOT / "sonic_release/model_decoder.onnx"
_SONIC_ENCODER = ASSET_ROOT / "sonic_release/model_encoder.onnx"


def reset_sonic_joints_for_motion(
    env,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Reset the 43-DoF robot while applying the legacy 27-DoF reference pose."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = asset.data.default_joint_pos[env_ids].clone()
    joint_vel = asset.data.default_joint_vel[env_ids].clone()

    if hasattr(env, "start_motion_times"):
        env.motion_ids[env_ids] = torch.randint(
            0, env.total_motions, (len(env_ids),), device=env.device
        )
        motion_times = env.start_motion_times[env_ids].to(
            device=env.device, dtype=torch.float32
        )
        motion_ids = env.motion_ids[env_ids].to(device=env.device, dtype=torch.long)
        motion_res = env.motion_lib.get_motion_state(motion_ids, motion_times)
        joint_pos[:, asset_cfg.joint_ids] = motion_res["dof_pos"]

    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
