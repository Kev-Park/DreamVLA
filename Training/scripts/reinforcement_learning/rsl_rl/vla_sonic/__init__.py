"""SONIC policy interfaces for residual control and GR00T inference.

Includes token composition/decoding, coordinate transforms, action assembly,
and planner/native-model adapters. Import observation adapters explicitly after
initializing the simulator.
"""

# Eager re-exports: modules that have no heavy dependencies.
from .frame_transforms import (
    speed_to_mode,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    world_to_anchor_local_position,
    world_to_anchor_local_orientation,
    body_vel_to_world,
    world_vel_to_body,
    pelvis_relative_pose,
)
from .planner_wrapper import PlannerWrapper
from .utm_wrapper import UtmWrapper
from .planner_to_utm import (
    build_encoder_obs,
    build_g1_encoder_obs,
    build_decoder_obs,
    rot6d_to_quat_wxyz,
    ENCODER_LAYOUT,
    ENCODER_SLICES,
    ENCODER_TOTAL_DIM,
    DECODER_LAYOUT,
    DECODER_SLICES,
    DECODER_TOTAL_DIM,
)
from .vla_to_planner import build_planner_inputs, PlannerInputs
from .decoder_history import HistoryBuffer, DecoderHistory
from .action_assembler import (
    utm_body_29_to_env_27,
    utm_plus_vla_to_env_action,
    WAIST_ROLL_IDX,
    WAIST_PITCH_IDX,
)

# obs_to_policy is NOT eagerly imported: it depends on gear_sonic + a live
# Isaac Lab env. Import it explicitly at use-site:
#     from vla_sonic.obs_to_policy import ObsToPolicyAdapter, ObsAdapterConfig

__all__ = [
    "speed_to_mode",
    "quat_wxyz_to_xyzw",
    "quat_xyzw_to_wxyz",
    "world_to_anchor_local_position",
    "world_to_anchor_local_orientation",
    "body_vel_to_world",
    "world_vel_to_body",
    "pelvis_relative_pose",
    "PlannerWrapper",
    "UtmWrapper",
    "build_encoder_obs",
    "build_g1_encoder_obs",
    "build_decoder_obs",
    "rot6d_to_quat_wxyz",
    "ENCODER_LAYOUT",
    "ENCODER_SLICES",
    "ENCODER_TOTAL_DIM",
    "DECODER_LAYOUT",
    "DECODER_SLICES",
    "DECODER_TOTAL_DIM",
    "build_planner_inputs",
    "PlannerInputs",
    "HistoryBuffer",
    "DecoderHistory",
    "utm_body_29_to_env_27",
    "utm_plus_vla_to_env_action",
    "WAIST_ROLL_IDX",
    "WAIST_PITCH_IDX",
]
