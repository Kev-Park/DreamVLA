"""Residual token-adapter wrapper: frozen SONIC encoder → learned residual → frozen decoder.

Residual-policy-learning in SONIC token space. Per step:

    1. Build the G1-mode encoder input from motion_lib (10 future reference frames at
       0.1 s spacing — the exact ``build_g1_encoder_obs`` recipe eval_parquet_sonic.py
       validated, batched in torch).
    2. Run the FROZEN encoder → 64-D base token (FSQ-quantized by the ONNX itself).
    3. The rsl_rl policy (the "adapter") sees [env obs | base token] and outputs a 65-D
       action: 64-D token RESIDUAL + 1-D right-hand binary scalar.
    4. token = FSQ(base + residual_scale * tanh(residual)) → frozen decoder → env action.

With the adapter's output layer zero-initialized (see ``adapter_actor_critic.py``), step 0
behavior is EXACTLY zero-shot SONIC playback of the reference motion — walking, balance,
reaching all intact before any learning. PPO then learns a *delta* for the task. The
tanh bound is a hard anchor: behavior can never leave the ``residual_scale``-neighborhood
of the frozen base, so there is nothing to catastrophically forget.

Encoder input construction notes (mirrors eval_parquet_sonic.py:1179-1356):
  - motion_joint_positions_10frame_step5 (290): 10 frames × 29 joints, SONIC-IsaacLab
    INTERLEAVED order (NOT MUJOCO-grouped — see eval's 7f comment + policy_parameters.hpp:92).
    motion_lib's dof_pos is 27 joints in env JointNamesOrder → inverse-permute to SONIC-27,
    scatter to 29 with zeros at waist_roll/waist_pitch.
  - motion_joint_velocities_10frame_step5 (290): np.gradient-style central differences over
    the 10-frame window (dt = 0.1 s).
  - motion_anchor_orientation_10frame_step5 (60): per-frame rot6d of
    (R_robot_now)^-1 · R_ref_root(t+k·0.1), ROW-major flatten of mat[:, :2]
    (eval: ``_R_rel_k[:, :2].flatten("C")``).
  - encoder_mode_4 = [0,0,0,0] (G1 mode id 0 → slot stays all-zero).
  - All other slots zero-filled (G1-mode branch ignores them).
"""

from __future__ import annotations

import numpy as np
import torch

import isaaclab.utils.math as math_utils

from .planner_to_utm import ENCODER_SLICES, ENCODER_TOTAL_DIM
from .token_action_wrapper import (
    UTM_29_JOINT_NAMES,
    FSQ_MAX_NUM_TOKENS,
    FSQ_NUM_LEVELS,
    N_BODY_JOINTS,
    TOKEN_TOTAL_DIM,
    TokenActionDecoderVecEnvWrapper,
)

# SONIC G1-encoder lookahead: 10 frames at 0.1 s spacing (num_future_frames=10,
# dt_future_ref_frames=0.1 in sonic_release.yaml).
N_FUTURE_FRAMES = 10
FUTURE_DT = 0.1

# --- teleop encoder (native .pt only): VR 3-point + lower-body command. Mirrors gear_sonic
# config/manager_env/commands/terms/motion.yaml + mdp/observations.py (vr_3point_local_target,
# vr_3point_local_orn_target, command_multi_future_lower_body, motion_anchor_ori_heading).
TELEOP_3PT_BODIES = ["left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link"]
TELEOP_3PT_OFFSETS = [[0.18, -0.025, 0.0], [0.18, 0.025, 0.0], [0.0, 0.0, 0.35]]   # in each body's frame
# Lower-body joints in gear_sonic's MUJOCO order (lower_joint_indices_mujoco = range(12)).
TELEOP_LOWER_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]


def _patch_reshape_batch_dims(gm) -> int:
    """Make an onnx2torch GraphModule batch-polymorphic.

    ``model_encoder.onnx`` was exported at batch=1, which bakes the batch size into the
    shape constants of its Reshape nodes (e.g. ``[1, 1, 10, 58]``). A batched input
    (N, 1762) then fails with ``shape '[1, 1, 10, 58]' is invalid for input of size
    N*580``. Setting the LEADING dim of every such constant to -1 lets any batch size
    flow through (torch.reshape infers it), leaving the per-sample shape untouched.
    The decoder ONNX never needed this — its graph ops happen to be batch-polymorphic.

    Returns the number of patched constants.
    """
    def _resolve_constant_tensor(node):
        """Find the tensor behind a shape-constant FX node.

        onnx2torch materializes ONNX constants two ways:
          - initializers → ``get_attr`` nodes (tensor lives as a module attribute/buffer)
          - Constant ops → ``call_module`` nodes to an OnnxConstant submodule whose
            tensor is stored on the submodule (attribute ``value`` or its sole buffer).
            This is the form model_encoder.onnx uses (``constant_20 = self.Constant_20()``).
        """
        op = getattr(node, "op", None)
        if op == "get_attr":
            owner = gm
            for atom in node.target.split("."):
                owner = getattr(owner, atom)
            return owner if torch.is_tensor(owner) else None
        if op == "call_module":
            sub = gm.get_submodule(node.target)
            t = getattr(sub, "value", None)
            if torch.is_tensor(t):
                return t
            bufs = list(sub.buffers())
            if len(bufs) == 1:
                return bufs[0]
        return None

    patched = 0
    for node in gm.graph.nodes:
        if node.op != "call_module":
            continue
        submodule = gm.get_submodule(node.target)
        if "Reshape" not in type(submodule).__name__ or len(node.args) < 2:
            continue
        shape_tensor = _resolve_constant_tensor(node.args[1])
        if (
            shape_tensor is not None
            and shape_tensor.ndim == 1
            and not shape_tensor.dtype.is_floating_point
            and shape_tensor.numel() >= 1
            and int(shape_tensor[0]) == 1
        ):
            shape_tensor[0] = -1
            patched += 1
    return patched


def load_frozen_encoder(onnx_path: str, device):
    """Convert ``model_encoder.onnx`` to a frozen, BATCHED torch module.

    Same onnx2torch path as ``load_frozen_decoder``, plus the batch-dim patch above
    (the encoder export hardcodes batch=1 in its Reshape constants).
    """
    from onnx2torch import convert

    module = convert(onnx_path)
    module = module.to(device).eval()
    for p in module.parameters():
        p.requires_grad = False
    n_patched = _patch_reshape_batch_dims(module)
    n_buffers = sum(b.numel() for b in module.buffers())
    n_state = len(module.state_dict())
    print(f"[load_frozen_encoder] converted {onnx_path} → torch module "
          f"(buffer values={n_buffers}, state_dict keys={n_state}), frozen+eval; "
          f"patched {n_patched} Reshape batch dims (1 → -1) for batch-polymorphic forward")
    if n_state == 0 and n_buffers == 0:
        raise RuntimeError("Converted encoder has NO weights — conversion failed.")
    return module


class TokenAdapterVecEnvWrapper(TokenActionDecoderVecEnvWrapper):
    """Frozen-encoder + residual-adapter variant of the token-action wrapper.

    The policy action layout is unchanged (64 + 1 = 65), but the 64 body dims are now a
    RESIDUAL added to the frozen encoder's base token instead of the full token. The
    base token is appended to the policy observation (+64 obs dims) so the adapter knows
    what it is correcting.
    """

    def __init__(self, env, decoder, encoder, device, *, residual_scale: float = 0.3,
                 residual_transform: str = "additive", clip_actions=None,
                 pt_mode: bool = False, encoder_mode: str = "g1"):
        super().__init__(env, decoder, device, clip_actions=clip_actions)

        # encoder_mode (pt_mode only): "g1" = full-body joint reference (default); "teleop" =
        # the checkpoint's VR 3-point head: the reference's two wrists + torso point (+ fixed
        # offsets) in the reference pelvis frame, the reference lower-body joint command, and
        # the heading-normalized anchor. SONIC then synthesizes the rest of the body itself.
        assert encoder_mode in ("g1", "teleop"), encoder_mode
        if encoder_mode == "teleop" and not pt_mode:
            raise ValueError("encoder_mode=teleop requires a native .pt checkpoint (pt_mode)")
        self.encoder_mode = encoder_mode
        if encoder_mode == "teleop":
            import os as _os
            import pytorch_kinematics as _pk
            _urdf = _os.environ.get("HS_G1_URDF", "")
            if not _urdf:
                _here = _os.path.dirname(_os.path.abspath(__file__))   # Training/scripts/reinforcement_learning/rsl_rl/vla_sonic
                _urdf = _os.path.normpath(_os.path.join(_here, "..", "..", "..", "..", "HumanoidVerse",
                                                        "humanoidverse", "data", "robots", "g1", "g1_29dof.urdf"))
            if not _os.path.isfile(_urdf):
                raise FileNotFoundError(f"teleop mode needs the 29-DOF URDF for reference FK; not found: {_urdf} (set HS_G1_URDF)")
            self._tp_chain = _pk.build_chain_from_urdf(open(_urdf, "rb").read()).to(dtype=torch.float32, device=device)
            self._tp_lower_idx = [UTM_29_JOINT_NAMES.index(n) for n in TELEOP_LOWER_JOINTS]
            self._tp_offsets = torch.tensor(TELEOP_3PT_OFFSETS, dtype=torch.float32, device=device)   # (3,3)
            print(f"[token-adapter] TELEOP encoder mode: 3pt bodies={TELEOP_3PT_BODIES}, urdf={_urdf}")

        # pt_mode: native groot-era .pt checkpoint. The g1 encoder takes a 640-D
        # per-frame-interleaved input and the anchor is HEADING-normalized (yaw-only),
        # vs the v1.0 release ONNX which takes 1762-D flat slots with a body-frame anchor.
        self.pt_mode = bool(pt_mode)
        self.encoder = encoder
        self.residual_scale = float(residual_scale)
        # How the policy latent transforms the frozen base TOKEN before the FSQ snap.
        # The token is naturally grid-bounded by the snap in _decode_body_29, so all three
        # modes are safe (they never push the decoder off the codebook). See REWARD_REWORK_PLAN #3.
        #   "additive"       : body = base + residual_scale * tanh(latent)   (anchor to base; current default)
        #   "additive_free"  : body = base + residual_scale * latent   (UNCLIPPED per-dim offset; no tanh)
        #   "multiplicative" : body = base * (1 + residual_scale * tanh(latent))  (in-family gate; per-dim factor
        #                       in [1-scale, 1+scale]; note near-zero base dims move little)
        #   "multiplicative_free" : body = base * (1 + residual_scale * latent)  (UNCLIPPED per-dim scale
        #                       factor; no tanh, only residual_scale gains down the raw latent. Relies on
        #                       the FSQ snap's clamp for hard bounding. AdapterActorCritic zero-inits the
        #                       actor head, so the factor starts at exactly 1.0 (pure base passthrough).
        #                       Same caveat as "multiplicative": near-zero base dims move little.)
        #   "unclamped"      : body = base + latent   (raw additive on token; no anchor, relies on the FSQ snap)
        assert residual_transform in ("additive", "additive_free", "multiplicative",
                                  "multiplicative_free", "unclamped", "direct"), residual_transform
        self.residual_transform = residual_transform

        # The reference->SONIC-29 name-matched scatter perm (self._ref_to_sonic_perm) is built once
        # in the parent (TokenActionDecoderVecEnvWrapper) and shared by both the history seeding and
        # the encoder base-token input below, so both reference inputs use the SAME correct mapping.

        # Encoder input slices as (start, stop) tuples for torch column assignment.
        self._sl_pos = ENCODER_SLICES["motion_joint_positions_10frame_step5"]
        self._sl_vel = ENCODER_SLICES["motion_joint_velocities_10frame_step5"]
        self._sl_anchor = ENCODER_SLICES["motion_anchor_orientation_10frame_step5"]

        # Future time offsets (1, 10) — broadcast against (N, 1) current times.
        self._future_offsets = (
            torch.arange(N_FUTURE_FRAMES, device=self._dev, dtype=torch.float32) * FUTURE_DT
        ).unsqueeze(0)

        self._base_token = torch.zeros(self.num_envs, TOKEN_TOTAL_DIM, device=self._dev)
        # Most recent executed (FSQ-snapped) token, set every step in _decode_body_29.
        # Read by collect_sonic_adapter.py to record the true VLA supervision target.
        self._last_token: torch.Tensor | None = None
        self._update_base_token()
        print(
            f"[token-adapter] frozen-encoder residual adapter ready: residual_scale={self.residual_scale}, "
            f"residual_transform={self.residual_transform}, "
            f"base_token appended to obs (+{TOKEN_TOTAL_DIM} dims), policy action = "
            f"{TOKEN_TOTAL_DIM} residual + {self._policy_finger_dim} finger commands"
        )

    # ---------- token quantization (lattice snap, NOT full FSQ) ----------

    def _decode_body_29(self, body_latent: torch.Tensor) -> torch.Tensor:
        """(N, 64) composed token (base + residual) → (N, 29) body command.

        OVERRIDES the parent: the parent applies the full FSQ transform
        ``round((z + shift).tanh() * 15.48 - 0.5) / 16``, which is correct for the
        from-scratch policy's UNBOUNDED latent but WRONG here — the frozen encoder's
        base token is ALREADY FSQ-quantized, and FSQ is not idempotent: the tanh
        squashes on-grid values toward zero (1.0 → 0.75, 0.5 → 0.44), distorting the
        base token and pushing the decoder off-distribution even at residual = 0.

        Instead: snap ``base + residual`` to the same FSQ lattice (step 1/16, range
        [-1, 15/16] for 32 levels) by plain rounding. At residual = 0 this is an exact
        passthrough of the encoder's token — byte-identical to the validated
        eval_parquet_sonic.py encoder→decoder path.
        """
        half_width = 16.0  # FSQ levels 32 → half_width = 32 // 2
        token = torch.clamp(
            torch.round(body_latent * half_width) / half_width,
            min=-1.0, max=(half_width - 1.0) / half_width,
        )
        # Stash the executed (base + learned residual, FSQ-snapped) token so data
        # collection can record the EXACT token that drove the decoder this step —
        # the correct VLA supervision target. Mirrors the real robot's
        # ``proprio["token_state"]`` (run_data_exporter.py). (N, 64), on the FSQ grid.
        self._last_token = token.detach()
        obs = self._build_obs_dict(token).to(torch.float32)
        out = self.decoder(obs)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.reshape(self.num_envs, -1)[:, :N_BODY_JOINTS]

    # ---------- base-token computation ----------

    def set_base_override(self, tok) -> None:
        """Use an EXTERNAL token as the residual's base instead of the reference lookahead.

        The residual both OBSERVES the base token and composes its correction onto it, so the
        override has to replace it in one place to keep those consistent. Passing the student's
        token here turns the expert from a reference tracker into a corrector of the student,
        which is the only way to ask whether the reference clock is needed in the token path at
        all. None restores reference behaviour; unused, this changes nothing.
        """
        if tok is None:
            self._base_override = None
            return
        t = torch.as_tensor(tok, device=self._dev, dtype=torch.float32)
        self._base_override = t.reshape(self.num_envs, TOKEN_TOTAL_DIM)

    def _update_base_token(self) -> None:
        """Run the frozen encoder on the current 1.0 s reference lookahead window."""
        if getattr(self, "_base_override", None) is not None:
            self._base_token = self._base_override
            return
        N = self.num_envs
        unw = self.unwrapped
        with torch.no_grad():
            # (N, 10) motion times — current + k*0.1 s.
            t_now = unw.episode_length_buf * unw.step_dt + unw.start_motion_times.clone().detach().to(
                device=self._dev, dtype=torch.float32
            )
            times = (t_now.unsqueeze(1) + self._future_offsets).reshape(-1)            # (N*10,)
            ids = unw.motion_ids.repeat_interleave(N_FUTURE_FRAMES)                    # (N*10,)
            res = unw.motion_lib.get_motion_state(ids, times)

            # Reference joints: env27 order → SONIC-IsaacLab 29 (zeros at waist roll/pitch).
            dof_env = res["dof_pos"].reshape(N, N_FUTURE_FRAMES, -1)                   # (N,10,n_ref) motion_lib.joint_names order
            pos29 = torch.zeros(N, N_FUTURE_FRAMES, N_BODY_JOINTS, device=self._dev)
            pos29[..., self._ref_to_sonic_perm] = dof_env                              # name-matched scatter ref -> SONIC-29

            # Central-difference velocities over the window (np.gradient equivalent).
            vel29 = torch.zeros_like(pos29)
            vel29[:, 1:-1] = (pos29[:, 2:] - pos29[:, :-2]) / (2.0 * FUTURE_DT)
            vel29[:, 0] = (pos29[:, 1] - pos29[:, 0]) / FUTURE_DT
            vel29[:, -1] = (pos29[:, -1] - pos29[:, -2]) / FUTURE_DT

            # Per-frame anchor rot6d: (R_robot_now)^-1 · R_ref_root(t+k·0.1), row-major
            # flatten of the first two matrix COLUMNS (eval: _R_rel_k[:, :2].flatten("C")).
            robot_quat = unw.scene["robot"].data.root_quat_w                            # (N, 4) wxyz
            if self.pt_mode:
                # HEADING-normalized anchor: canonicalize by the robot's yaw only, so the
                # robot's own pitch/roll no longer rotate the reference target.
                # (gear_sonic commands.py::root_rot_dif_heading_multi_future)
                robot_quat = math_utils.yaw_quat(robot_quat)
            robot_quat_rep = robot_quat.repeat_interleave(N_FUTURE_FRAMES, dim=0)       # (N*10, 4)
            ref_quat = res["root_rot"]                                                  # (N*10, 4) wxyz
            rel = math_utils.quat_mul(math_utils.quat_conjugate(robot_quat_rep), ref_quat)
            mat = math_utils.matrix_from_quat(rel)                                      # (N*10, 3, 3)
            rot6d = mat[:, :, :2].reshape(N, N_FUTURE_FRAMES, 6)                        # row-major ✓

            if self.pt_mode and self.encoder_mode == "teleop":
                # (N, 267) teleop encoder input, gear_sonic layout:
                #   command_multi_future_lower_body (240) = cat([lower pos x10 frames, lower vel x10])
                #   vr_3point_local_target (9)      = 3pt positions in the REFERENCE pelvis frame
                #   vr_3point_local_orn_target (12) = 3pt quats (wxyz) in the reference pelvis frame
                #   motion_anchor_ori_heading (6)   = rot6d of yaw(robot)^-1 . R_ref_pelvis(now)
                # The reference FK is evaluated in the URDF base (pelvis) frame, which IS the
                # anchor-local frame the observation terms compute (anchor_body = pelvis).
                lo = self._tp_lower_idx
                cmd_lb = torch.cat([pos29[..., lo].reshape(N, -1), vel29[..., lo].reshape(N, -1)], dim=1)  # (N,240)
                q_now = pos29[:, 0]                                                       # (N,29) SONIC-29 order, frame 0
                fk = self._tp_chain.forward_kinematics({n: q_now[:, i] for i, n in enumerate(UTM_29_JOINT_NAMES)})
                pts, qts = [], []
                for bi, bname in enumerate(TELEOP_3PT_BODIES):
                    m = fk[bname].get_matrix()                                            # (N,4,4) pelvis-frame
                    r = m[:, :3, :3]; pos = m[:, :3, 3]
                    pts.append(pos + torch.bmm(r, self._tp_offsets[bi].view(1, 3, 1).expand(N, -1, -1)).squeeze(-1))
                    qts.append(math_utils.quat_from_matrix(r))                            # wxyz
                pts3 = torch.cat(pts, dim=1)                                              # (N,9)
                qts3 = torch.cat(qts, dim=1)                                              # (N,12)
                anc_now = rot6d[:, 0, :]                                                  # (N,6) heading-normalized, current frame
                buf = torch.cat([cmd_lb, pts3, qts3, anc_now], dim=1)                     # (N,267)
                if not getattr(self, "_teleop_printed", False):
                    self._teleop_printed = True
                    print("[token-adapter TELEOP @ first call, env 0] 3pt pos (pelvis frame): "
                          + ", ".join(f"{b}={[round(v, 3) for v in pts[i][0].tolist()]}" for i, b in enumerate(TELEOP_3PT_BODIES))
                          + f" | lower cmd[frame0]={[round(v, 3) for v in pos29[0, 0, lo].tolist()]}")
            elif self.pt_mode:
                # (N, 640): command_multi_future = cat([all 10 pos frames, all 10 vel
                # frames]) -> reshape (N,10,58); anchor -> (N,10,6); cat on the feature
                # dim, then flatten. The temporal split is nominal (slot k is NOT frame
                # k's pos+vel) but reproduces gear_sonic exactly -- see sonic_pt.py.
                cmd = torch.cat([pos29.reshape(N, -1), vel29.reshape(N, -1)], dim=1)     # (N,580)
                cmd_nf = cmd.view(N, N_FUTURE_FRAMES, -1)                                # (N,10,58)
                anc_nf = rot6d.reshape(N, -1).view(N, N_FUTURE_FRAMES, -1)               # (N,10,6)
                buf = torch.cat([cmd_nf, anc_nf], dim=-1).reshape(N, -1)                 # (N,640)
            else:
                # Assemble the (N, 1762) encoder input. G1 mode id = 0 → mode slot stays zero.
                buf = torch.zeros(N, ENCODER_TOTAL_DIM, device=self._dev, dtype=torch.float32)
                buf[:, self._sl_pos] = pos29.reshape(N, -1)
                buf[:, self._sl_vel] = vel29.reshape(N, -1)
                buf[:, self._sl_anchor] = rot6d.reshape(N, -1)

            out = self.encoder(buf)
            if isinstance(out, (tuple, list)):
                out = out[0]
            if self.pt_mode:
                # The release ONNX bakes FSQ into the graph, so its output is already on
                # the codebook grid. The raw .pt MLP does NOT -- the quantizer is a
                # separate module in gear_sonic -- so quantize here to land the base token
                # on the same grid the decoder was trained against.
                out = out.reshape(N, FSQ_MAX_NUM_TOKENS, FSQ_NUM_LEVELS)
                out, _ = self.fsq(out)
            self._base_token = out.reshape(N, TOKEN_TOTAL_DIM).to(torch.float32)

            # ---- one-shot self-parity diagnostic (env 0, first call) ----
            # At reset the robot is initialized AT the reference pose, so frame-0 of the
            # encoder input must match the robot's live state. Mismatches localize bugs:
            #   pos_err large (~rad)      → joint-order mapping wrong (perm/scatter)
            #   anchor far from identity  → frame/quat convention wrong (rot6d of
            #                                R_robot⁻¹·R_ref(now) ≈ I → [1,0,0,1,0,0]
            #                                row-major at reset)
            #   token degenerate (~const) → encoder input layout/batching wrong
            if not getattr(self, "_parity_printed", False):
                self._parity_printed = True
                q_sonic_live = self._gather_sonic(unw.scene["robot"].data.joint_pos)   # (N, 29)
                pos_err = (pos29[0, 0] - q_sonic_live[0]).abs()
                ident_rot6d = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], device=self._dev)
                anchor_err = (rot6d[0, 0] - ident_rot6d).abs().max()
                print("[token-adapter PARITY @ first call, env 0]")
                print(f"  max|enc_pos[frame0] - robot_joint_pos(sonic)| = {pos_err.max().item():.4f} rad "
                      f"(expect <~0.05 at reset; >0.5 ⇒ joint-order bug)")
                print(f"  worst joints (sonic idx): {pos_err.topk(3).indices.tolist()} "
                      f"errs {pos_err.topk(3).values.tolist()}")
                print(f"  max|anchor_rot6d[frame0] - identity(row-major)| = {anchor_err.item():.4f} "
                      f"(expect <~0.1 at reset; ~1+ ⇒ frame/flatten bug)")
                print(f"  vel[frame0] L2 = {vel29[0, 0].norm().item():.4f} (expect small at reset)")
                # Lookahead-advancement check: do frames 1-9 actually unfold the future
                # motion, or are all 10 frames collapsed onto the reset pose? A collapsed
                # lookahead (≈0) means the encoder never sees future motion → emits a
                # "stand still" token forever → robot ignores the reference. Non-zero =
                # the lookahead is advancing in time as intended.
                spread = (pos29[0, -1] - pos29[0, 0]).abs().max()
                per_frame = [round((pos29[0, k] - pos29[0, 0]).abs().max().item(), 3) for k in range(N_FUTURE_FRAMES)]
                print(f"  lookahead spread max|pos[frame9]-pos[frame0]| = {spread.item():.4f} "
                      f"(>0 ⇒ lookahead advances; ≈0 ⇒ COLLAPSED lookahead bug or stationary motion)")
                print(f"  per-frame max|pos[k]-pos[0]| = {per_frame}")
                print(f"  times[env0] = {[round(v, 3) for v in times.reshape(N, N_FUTURE_FRAMES)[0].tolist()]} "
                      f"(must be 10 DISTINCT increasing values 0.1s apart)")
                print(f"  base_token[0][:8] = {[round(v, 3) for v in self._base_token[0, :8].tolist()]}")
                print(f"  base_token stats: min={self._base_token.min().item():.3f} "
                      f"max={self._base_token.max().item():.3f} "
                      f"std={self._base_token.std().item():.3f} (degenerate ≈ 0-std ⇒ input layout bug)")

    def _append_base_token(self, obs):
        """Append the (fresh) base token to the policy obs group."""
        obs["policy"] = torch.cat([obs["policy"], self._base_token], dim=-1)
        return obs

    # ---------- vec-env API ----------

    def get_observations(self):
        out = super().get_observations()
        if isinstance(out, tuple):
            obs, extras = out
            return self._append_base_token(obs), extras
        return self._append_base_token(out)

    def reset(self):
        obs, extras = super().reset()
        self._update_base_token()
        return self._append_base_token(obs), extras

    def compose(self, latent: torch.Tensor) -> torch.Tensor:
        """Residual composition on the TOKEN for the CURRENT state: (N,65) residual latent ->
        (N,65) [composed body token (pre-snap) | finger scalar]. Pure function of the cached base
        token; does not step. ``snap`` puts the body part on the FSQ grid = the executed token."""
        latent = latent.to(self._dev)
        z = latent[:, :TOKEN_TOTAL_DIM]
        if self.residual_transform == "additive":
            # hard tanh bound keeps the token within residual_scale of the frozen base — anchor.
            body = self._base_token + self.residual_scale * torch.tanh(z)
        elif self.residual_transform == "multiplicative":
            # in-family per-dimension gate: factor in [1-scale, 1+scale] around the base token.
            body = self._base_token * (1.0 + self.residual_scale * torch.tanh(z))
        elif self.residual_transform == "additive_free":
            # body = base + scale * z. Additive analogue of "multiplicative_free": a per-dimension
            # OFFSET, gained down by residual_scale, with no tanh. Unlike the multiplicative forms
            # this can move a base-token dimension that sits at zero (a multiplicative factor
            # cannot), so the residual can express corrections the multiplicative family cannot
            # reach. Zero-init head => exactly the base token at the start of training. As with
            # multiplicative_free the FSQ snap's clamp is the only hard bound.
            body = self._base_token + self.residual_scale * z
        elif self.residual_transform == "multiplicative_free":
            # unclipped per-dim scale factor (1 + scale*z); zero-init head => exactly 1.0 at start.
            # No tanh: the FSQ snap's clamp is the only hard bound.
            body = self._base_token * (1.0 + self.residual_scale * z)
        elif self.residual_transform == "direct":
            # Actor predicts the token itself. Keep observations and finger action unchanged;
            # the decoder still applies the same FSQ lattice rounding/clamping as residuals.
            body = z
        else:  # "unclamped": raw additive on the token, no anchor (safe due to the FSQ snap).
            body = self._base_token + z
        return torch.cat([body, latent[:, TOKEN_TOTAL_DIM:]], dim=1)

    @staticmethod
    def snap(token: torch.Tensor) -> torch.Tensor:
        """FSQ-lattice snap (step 1/16, 32 levels) -- identical to the one applied before the decoder."""
        half_width = 16.0
        return torch.clamp(torch.round(token * half_width) / half_width, min=-1.0, max=(half_width - 1.0) / half_width)

    def expert_token(self, latent: torch.Tensor) -> torch.Tensor:
        """(N,64) token the residual policy's latent WOULD execute at the current state (DAgger label)."""
        return self.snap(self.compose(latent)[:, :TOKEN_TOTAL_DIM]).detach()

    def step_composed(self, composed: torch.Tensor):
        """Step with an already-composed (N,65) [token | finger] latent, bypassing the residual
        composition -- used when another controller (e.g. a VLA) drives the robot while the
        residual only supplies labels. The base token is refreshed afterwards as in ``step``."""
        obs, rew, dones, extras = super().step(composed.to(self._dev))
        self._update_base_token()
        return self._append_base_token(obs), rew, dones, extras

    def step(self, latent: torch.Tensor):
        composed = self.compose(latent)

        obs, rew, dones, extras = super().step(composed)

        # Recompute the base token for the post-step state (episode_length_buf has
        # advanced; reset envs were re-seeded by the parent) so the obs the policy
        # sees next step carries the matching lookahead token.
        self._update_base_token()
        return self._append_base_token(obs), rew, dones, extras
