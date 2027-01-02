"""Six registered scenes with reference-centered per-finger residual control."""
import json
import os
from pathlib import Path

import torch
import isaaclab.sim as sim
import isaaclab.utils.math as math_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm, ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.envs import mdp

from .motion_tracking_interactive_base import ObservationsCfg as BodyObservations
from .motion_tracking_pick_env import (
    G1PickContinuousFingersEnvCfg, MotionTrackRewardsCfg, MotionTrackTerminationsCfg)
from isaaclab_tasks.manager_based.motion_tracking.g1.motion_tracking_env import target_ref
from .agents.rsl_rl_ppo_cfg import G1FlatPPORunnerCfg


@configclass
class ReconstructionPPORunnerCfg(G1FlatPPORunnerCfg):
    save_interval=250
    experiment_name="reconstruction6_per_digit"

    def __post_init__(self):
        super().__post_init__()
        self.save_interval=250
        self.experiment_name="reconstruction6_per_digit"


def reference(env, offset=0.):
    time=env.episode_length_buf*env.step_dt+env.start_motion_times+offset
    return env.motion_lib.get_motion_state(env.motion_ids,time)


def finger_ids(env):
    if not hasattr(env,"_recon_finger_ids"):
        from vla_sonic.digit_control import FINGER_NAMES
        robot=env.scene["robot"]
        env._recon_finger_ids=torch.tensor([robot.joint_names.index(n) for n in FINGER_NAMES],
                                           device=env.device)
    return env._recon_finger_ids


def hand_state(env):
    if not hasattr(env,"motion_lib"):
        return torch.zeros((env.num_envs,42),device=env.device)
    robot=env.scene["robot"]
    idx=finger_ids(env)
    return torch.cat([robot.data.joint_pos[:,idx],robot.data.joint_vel[:,idx],
                      reference(env)["finger_pos"]],dim=-1)


def object_state(env):
    if not hasattr(env,"motion_lib"):
        return torch.zeros((env.num_envs,26),device=env.device)
    if not hasattr(env,"_recon_shapes"):
        env._recon_shapes=torch.tensor(env.cfg.reconstruction_shapes,device=env.device)
    actual=env.scene["object"].data.root_state_w.clone()
    actual[:,:3]-=env.scene.env_origins
    return torch.cat([actual,reference(env)["object_poses"],
                      env._recon_shapes[env.motion_ids]],dim=-1)


def hand_reward(env):
    from vla_sonic.digit_control import finger_tracking_reward
    return finger_tracking_reward(env.scene["robot"].data.joint_pos[:,finger_ids(env)],
                                  reference(env)["finger_physical_pos"])


def object_reward(env):
    # Use measured independent object poses rather than legacy palm synthesis.
    obj=env.scene["object"]
    target=reference(env)["object_poses"]
    distance=(obj.data.root_pos_w-env.scene.env_origins-target[:,:3]).square().sum(-1)
    angle=math_utils.quat_error_magnitude(obj.data.root_quat_w,target[:,3:])
    return torch.exp(-distance/.1**2-angle.square()/.5**2)


def reset_reconstruction(env, env_ids, initial_robot_xy=None, initial_robot_stance=None):
    if not hasattr(env,"motion_lib"):
        return
    if env.num_envs%6:
        raise ValueError("Equal six-scene training requires an environment count divisible by six")
    if not hasattr(env,"_reconstruction_assignment"):
        names=[c["clip"] for c in env.motion_lib.manifest["clips"]]
        assignments=[]
        for i in range(env.num_envs):
            tags=[env.scene.stage.GetPrimAtPath(f"/World/envs/env_{i}/{asset}").GetAttribute(
                "reconstruction:clip").Get() for asset in ("Kitchen","Object")]
            if tags[0]!=tags[1] or tags[0] not in names:
                raise ValueError("Room and object reference bindings differ")
            assignments.append(names.index(tags[0]))
        if any(assignments.count(i)!=env.num_envs//6 for i in range(6)):
            raise ValueError("The six scene assignments are not equally represented")
        env._reconstruction_assignment=torch.tensor(assignments,device=env.device)
    robot, obj=env.scene["robot"], env.scene["object"]
    env.motion_ids[env_ids]=env._reconstruction_assignment[env_ids]
    env.start_motion_times[env_ids]=0.
    ids=env.motion_ids[env_ids]
    zero=torch.zeros(len(ids),device=env.device)
    state=env.motion_lib.get_motion_state(ids,zero)
    later=env.motion_lib.get_motion_state(ids,zero+env.step_dt)
    if initial_robot_stance is not None:
        # Diagnostic reference data only. Initialize through the same reset
        # as every other clip. No extra step, pose write, or applied force.
        if initial_robot_xy is not None or not 0.<env.step_dt<=1./30.:
            raise ValueError("A refitted stance requires a single 30 Hz source")
        if not hasattr(env,"_reconstruction_refit"):
            table=torch.as_tensor(initial_robot_stance["first_two_frames"],
                    dtype=state["dof_pos"].dtype,device=env.device)
            joints=initial_robot_stance["joints"]
            allowed=[n for n in env.motion_lib.joint_names if any(k in n for k in ("hip_","knee_","ankle_"))]
            if (joints!=allowed or len(joints)!=12 or table.shape!=(6,env.num_envs//6,2,15)
                    or not torch.isfinite(table).all() or table[...,3:].abs().max()>.39501
                    or torch.linalg.norm(table[...,:3],dim=-1).max()>.10101):
                raise ValueError("Invalid leg or pelvis reference at reset")
            starts=torch.empty((env.num_envs,2,15),device=env.device,dtype=table.dtype)
            for m,entry in enumerate(table):
                starts[env._reconstruction_assignment==m]=entry
            env._reconstruction_refit=(starts,[env.motion_lib.joint_names.index(n) for n in joints])
        starts,cols=env._reconstruction_refit
        delta=starts[env_ids]
        for sample,inc in ((state,delta[:,0]),(later,torch.lerp(delta[:,0],delta[:,1],30.*env.step_dt))):
            sample["root_pos"]=sample["root_pos"]+inc[:,:3]
            sample["dof_pos"]=sample["dof_pos"].clone()
            sample["dof_pos"][:,cols]+=inc[:,3:]
    body_idx=[robot.joint_names.index(n) for n in env.motion_lib.joint_names]
    fingers=finger_ids(env)
    pos=robot.data.default_joint_pos[env_ids].clone()
    vel=torch.zeros_like(pos)
    pos[:,body_idx]=state["dof_pos"]
    pos[:,fingers]=state["finger_pos"]
    vel[:,body_idx]=(later["dof_pos"]-state["dof_pos"])/env.step_dt
    vel[:,fingers]=(later["finger_pos"]-state["finger_pos"])/env.step_dt
    robot.write_joint_state_to_sim(pos,vel,env_ids=env_ids)
    def root(asset, pose, next_pose):
        actual=pose.clone()
        actual[:,:3]+=env.scene.env_origins[env_ids]
        if asset is robot and initial_robot_xy is not None:
            # Explicit placement trials only. Apply the same translation to
            # the entire articulated robot at creation of each episode.
            # The reference velocities, floor height and object are fixed.
            if not hasattr(env, "_reconstruction_reset_xy"):
                table=torch.as_tensor(initial_robot_xy,dtype=actual.dtype,device=env.device)
                if table.shape!=(6,env.num_envs//6,2) or not torch.isfinite(table).all():
                    raise ValueError("Expected a finite initial XY table per motion and copy")
                if torch.linalg.norm(table,dim=-1).max()>.10001:
                    raise ValueError("Diagnostic placement exceeds 10 cm")
                xy=torch.empty((env.num_envs,2),device=env.device,dtype=actual.dtype)
                for m,placements in enumerate(table):
                    xy[env._reconstruction_assignment==m]=placements
                env._reconstruction_reset_xy=xy
            actual[:,:2]+=env._reconstruction_reset_xy[env_ids]
        linear=(next_pose[:,:3]-pose[:,:3])/env.step_dt
        delta=math_utils.quat_mul(next_pose[:,3:],math_utils.quat_conjugate(pose[:,3:]))
        angular=math_utils.axis_angle_from_quat(delta)/env.step_dt
        asset.write_root_pose_to_sim(actual,env_ids=env_ids)
        asset.write_root_velocity_to_sim(torch.cat([linear,angular],-1),env_ids=env_ids)
    root(robot,torch.cat([state["root_pos"],state["root_rot"]],-1),
         torch.cat([later["root_pos"],later["root_rot"]],-1))
    root(obj,state["object_poses"],later["object_poses"])


@configclass
class ReconstructionEvents:
    reset = EventTerm(func=reset_reconstruction,mode="reset")


@configclass
class ReconstructionObservations:
    @configclass
    class PolicyCfg(BodyObservations.PolicyCfg):
        target_ref_curr=ObsTerm(func=target_ref,params={"visualize_markers":False})
        target_ref_next=ObsTerm(func=target_ref,params={"time_offset":.1,"visualize_markers":False})
        target_ref_next_next=ObsTerm(func=target_ref,params={"time_offset":.2,"visualize_markers":False})
        fingers=ObsTerm(func=hand_state)
        object=ObsTerm(func=object_state)
    policy: PolicyCfg = PolicyCfg()


@configclass
class ReconstructionRewards(MotionTrackRewardsCfg):
    tracking_fingers=RewTerm(func=hand_reward,weight=1.)
    object_tracking=RewTerm(func=object_reward,weight=2.)
    action_rate_l2=RewTerm(func=mdp.action_rate_l2,weight=-.1)
    joint_limit=RewTerm(func=mdp.joint_pos_limits,weight=-10.,
                       params={"asset_cfg":SceneEntityCfg("robot",joint_names=[".*"])})
    undesired_contacts=RewTerm(func=mdp.undesired_contacts,weight=-.1,
        params={"sensor_cfg":SceneEntityCfg("contact_forces",body_names=[
            "^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)"
            "(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$)"
            "(?!left_elbow_link$)(?!right_elbow_link$)"
            "(?!left_rubber_hand$)(?!right_rubber_hand$)(?!.*hand_).*"]),
            "threshold":1.})


@configclass
class G1ReconstructionEnvCfg(G1PickContinuousFingersEnvCfg):
    hand_control: str = "per_digit_reference"
    ref_motions_path: str = ""
    reconstruction_shapes: list = []
    events: ReconstructionEvents = ReconstructionEvents()
    observations: ReconstructionObservations = ReconstructionObservations()
    rewards: ReconstructionRewards = ReconstructionRewards()
    terminations: MotionTrackTerminationsCfg = MotionTrackTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        # Kit resolves USD references as asset URLs. Give the existing robot an
        # absolute filesystem path rather than a working-directory-relative URL.
        self.scene.robot.spawn.usd_path=str(Path(self.scene.robot.spawn.usd_path).resolve())
        file=os.environ.get("HS_RECONSTRUCTION_ASSETS","")
        if not file:
            raise ValueError("Set HS_RECONSTRUCTION_ASSETS to the exported bundle.json")
        doc=json.loads(Path(file).expanduser().read_text())
        self.ref_motions_path=doc["reference_dir"]
        self.reconstruction_shapes=[c["shape"]+c["extent"]+[c["mass_kg"]] for c in doc["clips"]]
        self.scene.num_envs=6
        self.scene.env_spacing=12.
        self.scene.replicate_physics=False
        self.scene.kitchen=AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Kitchen",
            spawn=sim.MultiUsdFileCfg(usd_path=[c["room"] for c in doc["clips"]],random_choice=False))
        self.scene.object=RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.,0.,3.)),
            spawn=sim.MultiUsdFileCfg(
                usd_path=[c["object"] for c in doc["clips"]],random_choice=False,
                rigid_props=sim.RigidBodyPropertiesCfg(max_angular_velocity=1000.,
                                                      max_depenetration_velocity=1.)))
        self.scene.camera=None
        self.scene.sky_light.spawn.texture_file=None
        self.episode_length_s=12.
