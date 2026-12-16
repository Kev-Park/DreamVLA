"""Declarative multi-body, multi-phase contact-graph specification for unified whole-body TO."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from anyto.math import INF, INT_NODES, MOTOR_KNEE, SA, SL, SV
from anyto.robot import Robot


@dataclass(frozen=True)
class DimensionlessCostCfg:
    """Single universal dimensionless cost & actuator-margin configuration shared across all tasks."""

    # Stage integrand weights (integrated with dimensionless weight (h / T_c) * sw;
    # every term is normalized by Froude scales L_c=h_ref, T_c=sqrt(h_ref/g), V_c=sqrt(g*h_ref),
    # Omega_c=sqrt(g/h_ref), A_lin=g, A_ang=g/h_ref, F_c=m*g, P_c=m*sqrt(g*h_ref), tau_max, w_max).
    # Per-joint and per-DoF terms are normalized by nj / nv / n_np so every task and robot
    # from 6 to 29+ DoF preserves the calibrated Froude balance across parkour, apparatus, and multi-body TO.
    w_u: float = 0.45              # actuator effort: mean((tau / tau_max)^2)
    w_post: float = 0.16           # contact nominal posture prior: mean(((q_j - q_nom) / s_q)^2)
    w_post_air: float = 0.16       # airborne nominal posture prior: mean(((q_j - q_nom) / s_q)^2)
    w_free_post: float = 0.0       # optional unloaded non-support limb posture floor (0 = same as w_post)
    w_tuck: float = 0.25           # aerial compactness bell: bell(s) * compact(q_j) / compact_0
    tuck_relax: float = 0.65       # posture relaxation factor at peak tuck
    w_swim: float = 1.50           # anti-limb-swimming: ||L_j / (m * h_ref * sqrt(g * h_ref))||^2
    w_sym_q: float = 0.60          # sagittal mirror position symmetry (mean per pair)
    w_sym_v: float = 0.03          # sagittal mirror velocity symmetry (normalized by Omega_c^2)
    w_scissor_air: float = 0.0     # optional anti-scissor deadzone hinge (strictly scaled by sym_scale)
    w_np: float = 0.35             # non-pitch joint position regularization: mean(((q - q_nom) / min(s_q, 0.35))^2)
    w_np_v: float = 0.175          # non-pitch joint velocity regularization: mean((qd / Omega_c)^2)
    w_lat_q: float = 0.0           # optional smooth C^inf quartic wall per non-pitch joint
    w_qd: float = 0.045            # contact finite-joint velocity: mean((qd / w_max)^2)
    w_qd_air: float = 0.045        # airborne finite-joint velocity: mean((qd / w_max)^2)
    w_free_qd: float = 0.0         # optional unloaded non-support limb velocity floor (0 = same as w_qd)
    w_wheel: float = 0.04          # contact continuous-joint (wheel) velocity: mean((qd / w_max)^2)
    w_wheel_air: float = 3.20      # airborne continuous-joint (wheel) velocity: mean((qd / Omega_c)^2) stops mid-air spin
    w_acc: float = 0.008           # generalized acceleration: mean((a / a_char)^2)
    w_base_v: float = 0.01         # base linear/angular velocity: ||v_lin/V_c||^2 + ||v_ang/Omega_c||^2
    w_base_w_contact: float = 0.0  # optional contact base angular velocity damping: ||v_ang / Omega_c||^2
    w_spin_perp: float = 0.80      # off-axis angular velocity for pure-axis SpinGoal: ||w_perp / Omega_c||^2
    w_spin_align: float = 1.20     # spin-axis alignment for pure-axis SpinGoal: 1 - dot(axis, R @ axis_body)
    w_hub: float = 0.12            # rolling wheel hub horizontal velocity damping: ||v_hub / V_c||^2
    w_hub_hold: float = 16.0       # in-place wheel hub braking when ContactSpec.roll_box is set: sum(||v_hub / V_c||^2)
    w_pad_wz: float = 0.80         # in-place wheel yaw-spin damping when ContactSpec.roll_box is set: sum((w_z / Omega_c)^2)
    w_force: float = 3e-5          # contact force regularization: ||f / (m * g)||^2
    w_hint: float = 0.20           # universal posture-hint weight when PostureHint.weight is None
    w_start_settle: float = 0.0    # optional rest-start launch smoothness ramp
    w_end_settle: float = 0.0      # optional impact-landing rest-end settling ramp
    w_td_z: float = 0.0            # optional touchdown collapse floor

    # Interval smoothness, ringing damping, impulse & duration weights (all strictly dimensionless)
    w_time: float = 0.06           # dimensionless phase duration cost: T / T_c
    w_jerk: float = 0.006          # dimensionless pseudo-Huber jerk: huber_jerk(jerk_sq(a/a_char, h/T_c) / nv)
    w_da: float = 0.003            # endpoint acceleration step: mean(((a1 - a0) / a_char)^2)
    w_am: float = 0.024            # midpoint acceleration deviation: mean(((am - 0.5*(a0+a1)) / a_char)^2)
    w_du: float = 0.20             # torque smoothness: mean((du)^2)
    air_smooth_mult: float = 1.0   # optional flight smoothness multiplier on (w_jerk, w_da, w_am, w_du)
    w_df: float = 0.06             # contact force smoothness (normalized by F_c = m * g)
    w_imp: float = 0.003           # impact impulse cost: ||P_imp / (m * sqrt(g * h_ref))||^2
    w_td_f: float = 0.0            # optional shock-free touchdown force ramp on impact landings
    w_cv_int: float = 250.0        # Gauss-Legendre RING_NODES cubic-ringing contact-velocity damping
    w_mom: float = 0.0             # optional airborne centroidal momentum conservation penalty (0 = disabled by default)
    mom_tol: float | None = None   # optional hard end-to-end flight momentum/CoM drift box (None = disabled)
    w_res_int: float = 500.0       # interior base-residual quadratic penalty across INT_NODES (+ airborne ballistic CoM)

    # Universal actuator & collocation margins
    tau_margin: float = 0.95
    vel_margin: float = 0.97
    env_margin: float = 0.95
    motor_knee: float = MOTOR_KNEE
    res_box: float = 0.55
    int_nodes: tuple[float, ...] = INT_NODES


@dataclass
class BodySpec:
    """One articulated floating-base body in a MotionSpec."""

    name: str
    robot: Robot
    q_nom: np.ndarray
    h_ref: float | None = None
    sv: float = SV
    sa: float = SA
    sl: float = SL
    compact_fn: Any = None
    compact_scale: float | None = None
    res_box: float | None = None
    pos_bounds: Any = None
    quat_bound: float | None = None
    vel_bound: float | None = None
    use_symmetry_cost: bool = True
    use_non_pitch_cost: bool = True
    mirror_subspace: bool = False    # exact sagittal symmetry reduction (q=Eq*qr, v=Ev*vr, u=Eu*ur, f=Ef*fr)
    planar_lat_weight: float = 0.0   # optional lateral/yaw damping for planar aerial bodies

    def resolved_h_ref(self) -> float:
        return max(float(self.q_nom[2]) if self.h_ref is None else float(self.h_ref), 0.12)


@dataclass
class ContactSpec:
    """One active contact edge in a phase's contact graph.

    Supported kinds:
      - 'ee': flat-ground contacts via robot.ee[e] (point foot, flat sole, line sole, rolling wheel).
      - 'surface': point-set frames on a 3D plane (horizontal, vertical, tilted) or curved manifold with local friction cone.
      - 'bar_grip': hand frames gripping a cylindrical horizontal bar with radial+axial bar cone.
      - 'tether': unilateral tension-only cable/rope from `anchor_world` to limb frame(s).
      - 'coupled': Newton's-third-law bilateral contact between `body` (-f) and `body_b` (+f).
    """

    name: str
    body: str
    kind: str
    friction: float = 0.85
    impact: bool | None = None
    impact_weight: float | None = None
    impact_cone_fn: Callable | None = None
    force_scale: float | None = None
    skip_start_fixed: bool = True
    skip_end_fixed_v: bool = True

    # kind == 'ee'
    ee_indices: tuple[int, ...] = ()
    pt_only: tuple[int, ...] = ()
    z_st_box: float = 3e-3
    roll_box: float | None = None    # optional in-place wheel/pad hub horizontal excursion cap (x h_ref)

    # kind == 'surface'
    frame_ids: tuple[int, ...] = ()
    vel_frame_ids: tuple[int, ...] = ()
    z_plane: float = 0.0
    plane_point: tuple[float, float, float] | None = None
    plane_normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    pos_tol: float = 2e-3
    disk: tuple[float, float, float] | None = None          # (cx, cy, radius)
    extra_disk_frame_ids: tuple[int, ...] = ()              # e.g. heel corners kept inside disk
    box_xy: tuple[tuple[float, float], tuple[float, float]] | None = None  # ((xmin, xmax), (ymin, ymax))
    box_xyz: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None
    pin_xy: tuple[tuple[float, float], ...] | None = None   # per-frame pinned (x, y) with pin_tol
    pin_xyz: tuple[tuple[float, float, float], ...] | None = None  # per-frame 3D pinned (x, y, z) with pin_tol
    pin_tol: float = 3e-3
    surface_pos_fn: Any = None                              # optional curved-manifold fn(q) -> SX in [-pos_tol, pos_tol]
    surface_vel_fn: Any = None                              # optional curved-manifold fn(q, v) -> SX == 0
    surface_cone_fn: Any = None                             # optional fn(q, f_scaled) -> SX >= 0
    wrench_fn: Any = None                                   # optional fn(q, f_scaled) -> SX(nv) generalized wrench
    wrench_fn_b: Any = None                                 # optional fn(q_b, f_scaled) -> SX(nv_b) for coupled body_b
    nf_override: int | None = None                          # explicit force dim when using custom wrench_fn
    moment_channels: tuple[int, ...] = ()                   # channel indices in [N*m] scaled by m*g*L_c instead of m*g
    f_bounds: tuple[Any, Any] | None = None                 # optional (lb, ub) on unscaled force vector [N / N*m]
    pos_at_start_only: bool = False                         # enforce contact pos only at k=0 (rest held by zero vel)

    # kind == 'bar_grip' (ori_fn / ori_min also supported on 'surface')
    bar_center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    y_bounds: tuple[tuple[float, float], ...] = ()          # per-frame (y_lo, y_hi)
    grip_max_n: float = 1050.0
    impact_cap_ns: float | None = None                      # optional impulse cap [N*s]; default derives from grip_max_n * T_c
    ori_fn: Any = None                                      # fn(q) -> SX
    ori_min: float | np.ndarray = 0.88

    # kind == 'tether'
    anchor_world: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cable_length: float = 1.0
    cable_tol: float = 5e-3
    tension_min_n: float = 0.0
    tension_max_n: float = 2500.0

    # kind == 'coupled'
    body_b: str | None = None
    frame_ids_b: tuple[int, ...] = ()
    cone_fn: Any = None                                     # fn(q_b, f_scaled) -> SX >= 0
    pos_err_fn: Any = None                                  # optional custom fn(q_a, q_b) -> SX
    vel_err_fn: Any = None                                  # optional custom fn(q_a, v_a, q_b, v_b) -> SX
    coupled_ori_fn: Any = None                              # optional fn(q_a, q_b) -> SX
    coupled_ori_bounds: tuple[tuple[slice, float, float], ...] = ()


@dataclass
class ClearanceSpec:
    """Obstacle, floor, self-collision, or inter-body clearance constraint: fn(...) >= lb."""

    bodies: tuple[str, ...]
    fn: Any
    lb: float = 0.0
    at: str = 'nodes'          # 'nodes' | 'mid' | 'both' | 'interior' | 'all'
    knot_slice: slice | None = None
    skip_first: bool = True
    skip_start_fixed: bool = True


# ---- Declarative Goal / Waypoint Specifications ----

@dataclass
class StateFix:
    body: str
    q: np.ndarray | None = None
    v: np.ndarray | None = None
    at: int | str = 'start'    # 'start', 'end', or knot index


@dataclass
class BoxGoal:
    body: str
    idx: int | tuple[int, ...]
    lo: float | np.ndarray
    hi: float | np.ndarray
    at: int | str | slice = 'end'
    is_vel: bool = False


@dataclass
class QuatCone:
    body: str
    q_ref: np.ndarray
    min_dot: float
    at: int | str | slice = 'end'
    sign_invariant: bool = False


@dataclass
class OrientFix:
    """Exact sign-invariant SO(3) orientation constraint: quat_err(q_ref, q[3:7]) == 0."""
    body: str
    q_ref: np.ndarray
    at: int | str | slice = 'end'


@dataclass
class RotEntry:
    body: str
    row: int
    col: int
    lo: float = -INF
    hi: float = INF
    at: int | str | slice = 'end'


@dataclass
class JointBox:
    body: str
    q_ref_j: np.ndarray
    tol: float
    at: int | str = 'end'


@dataclass
class PostureHint:
    """Soft nominal-posture guidance over a knot slice (e.g. crouch absorption or final salute)."""
    body: str
    q_ref_j: np.ndarray
    knot_slice: slice
    weight: float | None = None


@dataclass
class RefTrackGoal:
    """Dimensionless reference-trajectory tracking objective via fixed-bound parameter variables (single SX block).

    Q_ref has shape (nq, n + 1). Uses smooth double-cover invariant quat_dist_sq on q[3:7].
    """
    body: str
    Q_ref: np.ndarray
    w_pos: float = 10.0
    w_ori: float = 5.0
    w_joint: float = 2.0
    knot_slice: slice | None = None
    pos_axes: tuple[int, ...] = (0, 1, 2)


@dataclass
class FrameGoal:
    """Declarative 3D frame position box constraint: oMf_p[frame_id][idx] in [lo, hi]."""
    body: str
    frame_id: int
    idx: int | tuple[int, ...]
    lo: float | np.ndarray
    hi: float | np.ndarray
    at: int | str | slice = 'end'


@dataclass
class FrameDiffGoal:
    """Declarative relative position constraint: (oMf_p[frame_a] - oMf_p[frame_b])[idx] in [lo, hi]."""
    body: str
    frame_a: int
    frame_b: int | None        # None means relative to body root q[:3]
    idx: int | tuple[int, ...]
    lo: float | np.ndarray
    hi: float | np.ndarray
    at: int | str | slice = 'end'


@dataclass
class MidpointGoal:
    """Declarative midpoint constraint: 0.5 * (oMf_p[frame_a] + oMf_p[frame_b])[idx] in [lo, hi]."""
    body: str
    frame_a: int
    frame_b: int
    idx: int | tuple[int, ...]
    lo: float | np.ndarray
    hi: float | np.ndarray
    at: int | str | slice = 'end'


@dataclass
class BodyVelGoal:
    """Declarative base linear velocity constraint expressed in body frame: (R^T v[:3])[idx] in [lo, hi]."""
    body: str
    idx: int | tuple[int, ...]
    lo: float | np.ndarray
    hi: float | np.ndarray
    at: int | str | slice = 'end'


@dataclass
class PeriodicGoal:
    """Exact C1-periodic boundary between first phase start and last phase end with optional spatial shift."""
    body: str
    shift_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    match_acc: bool = True
    match_forces: bool = True
    ignore_continuous: bool = True


@dataclass
class SpinGoal:
    """Monotone accumulated spin angle W = integral(axis . omega_world dt) across phases."""
    body: str
    axis: np.ndarray
    theta: float
    anti_windup: float = 0.65
    td_tol: float = 0.60
    tol: float = 0.0
    pure_axis: bool = False
    axis_body: np.ndarray | None = None
    pre_tol: float | None = None


@dataclass
class CustomKnotConstraint:
    """Escape-hatch knot constraint; counted in compilation telemetry to track DSL coverage."""
    bodies: tuple[str, ...]
    fn: Callable
    at: int | str | slice = 'end'
    uses_vel: bool = False


@dataclass
class PhaseSpec:
    """One phase in a multi-phase contact-graph motion."""

    name: str
    n: int
    T: tuple[float, float]
    contacts: tuple[ContactSpec, ...] = ()
    clearances: tuple[ClearanceSpec, ...] = ()
    goals: tuple[Any, ...] = ()
    q_nom_override: dict[str, np.ndarray] = field(default_factory=dict)
    tuck_bodies: dict[str, Any] = field(default_factory=dict)       # body -> float amp or callable(s)->bell
    sym_scale: dict[str, float] = field(default_factory=dict)       # body -> scale (default 1.0)
    np_scale: dict[str, float] = field(default_factory=dict)        # body -> scale (default 1.0)
    swim_scale: dict[str, float] = field(default_factory=dict)      # body -> scale (default 1.0 if flight else 0.0)
    posture_scale: dict[str, float] = field(default_factory=dict)   # body -> scale (default 1.0)
    grid_weights: np.ndarray | None = None
    int_nodes: tuple[float, ...] | None = None   # None inherits cost.int_nodes; () disables interior collocation
    inactive_bodies: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MotionSpec:
    """Complete declarative specification of a single- or multi-body whole-body motion task."""

    name: str
    bodies: tuple[BodySpec, ...]
    phases: tuple[PhaseSpec, ...]
    cost: DimensionlessCostCfg = field(default_factory=DimensionlessCostCfg)
    spin_goals: tuple[SpinGoal, ...] = ()
    periodic_goals: tuple[PeriodicGoal, ...] = ()
