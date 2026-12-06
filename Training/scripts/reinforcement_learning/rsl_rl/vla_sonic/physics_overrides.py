"""SONIC physics and optional object/hand overrides.

The training preset uses 200 Hz physics and decimation 4 (50 Hz control),
matching gear_sonic/config/manager_env/base_env.yaml and robots/g1.py.
The deploy preset preserves 50 Hz control with 500 Hz physics.
Apply the same preset during training and evaluation.
"""

from __future__ import annotations


# Both presets use 50 Hz control; only the physics substep changes.
PHYSICS_PRESETS = {
    "deploy": (1.0 / 500.0, 10),
    "training": (1.0 / 200.0, 4),
}


# Optional object mass override; unset preserves the task configuration.
def apply_object_mass_override(env_cfg, mass: float | None = None) -> float | None:
    """Override the scene object's mass in-place. Returns the applied mass, or None if unset."""
    import os

    if mass is None:
        raw = os.environ.get("HS_OBJ_MASS", "").strip()
        if not raw:
            return None
        mass = float(raw)
    try:
        spawn = env_cfg.scene.object.spawn
    except AttributeError:
        print("[physics] HS_OBJ_MASS set but env_cfg.scene.object.spawn is absent -- ignored")
        return None
    old = getattr(getattr(spawn, "mass_props", None), "mass", None)
    try:
        spawn.mass_props.mass = mass
    except AttributeError:
        import isaaclab.sim as sim_utils

        spawn.mass_props = sim_utils.MassPropertiesCfg(mass=mass)
    print(f"[physics] HS_OBJ_MASS: object mass {old} -> {mass} kg")
    return mass


def apply_sonic_physics_overrides(
    env_cfg,
    *,
    preset: str = "training",
    static_friction: float = 1.0,
    dynamic_friction: float = 1.0,
    enable_self_collisions: bool = True,
) -> None:
    """Override env_cfg physics in-place to match the SONIC decoder's run conditions.

    Wrapped in try/except per term because not every env variant exposes the same paths.

    Args:
        preset: "training" (200 Hz/dec-4, default — the gear_sonic training substep) or
            "deploy" (500 Hz/dec-10 — the real robot's motor-command rate).
    """
    # 1. Substep rate: see PHYSICS_PRESETS. Both yield 50 Hz control.
    # An explicit environment override takes precedence over the caller.
    import os as _os
    _env_preset = _os.environ.get("HS_PHYSICS_PRESET", "").strip()
    if _env_preset:
        print(f"[sonic-physics] HS_PHYSICS_PRESET: preset '{preset}' -> '{_env_preset}'")
        preset = _env_preset
    if preset not in PHYSICS_PRESETS:
        raise ValueError(f"unknown physics preset '{preset}'; choose from {list(PHYSICS_PRESETS)}")
    sim_dt, decimation = PHYSICS_PRESETS[preset]
    env_cfg.sim.dt = sim_dt
    env_cfg.decimation = decimation
    # One render per control step, as gear_sonic (modular_tracking_env_cfg.py:970). SimulationCfg
    # has no `decimation` field; the env's step count lives on env_cfg.decimation.
    env_cfg.sim.render_interval = decimation
    actual_step_ms = env_cfg.sim.dt * env_cfg.decimation * 1000.0
    actual_hz = 1.0 / (env_cfg.sim.dt * env_cfg.decimation)
    note = "matches gear_sonic training" if preset == "training" else "real-robot motor rate, NOT the training substep"
    print(f"[sonic-physics] preset='{preset}': sim.dt={env_cfg.sim.dt}s, decimation={env_cfg.decimation} "
          f"→ control step = {actual_step_ms:.1f} ms ({actual_hz:.1f} Hz) [{note}]")
    if abs(actual_hz - 50.0) > 0.5:
        raise RuntimeError(
            f"[sonic-physics] computed control rate {actual_hz:.1f} Hz != 50 Hz target — "
            f"check env_cfg.decimation path"
        )

    # 2. Fixed terrain friction (no randomization → distribution match).
    try:
        env_cfg.scene.terrain.physics_material.static_friction = static_friction
        env_cfg.scene.terrain.physics_material.dynamic_friction = dynamic_friction
        print(f"[sonic-physics] terrain friction fixed: static={static_friction} dynamic={dynamic_friction}")
    except AttributeError:
        print("[sonic-physics] terrain.physics_material not found — skipping terrain friction override")

    # 3. Fixed robot-body friction (no randomization).
    try:
        p = env_cfg.events.physics_material.params
        p["static_friction_range"] = (static_friction, static_friction)
        p["dynamic_friction_range"] = (dynamic_friction, dynamic_friction)
        print(f"[sonic-physics] body friction fixed: static={static_friction} dynamic={dynamic_friction}")
    except (AttributeError, KeyError):
        print("[sonic-physics] events.physics_material not found — skipping body friction override")

    # 4. Articulation solver position iterations (gear_sonic g1.py: position=8, velocity=4).
    try:
        env_cfg.scene.robot.spawn.articulation_props.solver_position_iteration_count = 8
        print("[sonic-physics] articulation solver_position_iteration_count = 8")
    except AttributeError:
        print("[sonic-physics] could not override articulation solver_position_iteration_count")

    # Match the self-contact regime used to train the frozen decoder.
    if enable_self_collisions:
        try:
            env_cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = True
            print("[sonic-physics] enabled_self_collisions = True (matches gear_sonic training)")
        except AttributeError:
            print("[sonic-physics] could not override enabled_self_collisions")


# Optional hand actuator overrides; unset values preserve task settings.
def apply_hand_gain_override(env_cfg, stiffness: float | None = None, damping: float | None = None,
                             effort: float | None = None, velocity: float | None = None):
    """Override the hand actuator gains/limits in-place.

    The pick task's hands group overrides the base robot gains. Its velocity
    limit can constrain closure speed independently of stiffness: a pi/2 step
    requires at least 1.57 s at 1 rad/s.
    """
    import os

    if stiffness is None:
        raw = os.environ.get("HS_HAND_STIFFNESS", "").strip()
        stiffness = float(raw) if raw else None
    if damping is None:
        raw = os.environ.get("HS_HAND_DAMPING", "").strip()
        damping = float(raw) if raw else None
    if effort is None:
        raw = os.environ.get("HS_HAND_EFFORT", "").strip()
        effort = float(raw) if raw else None
    if velocity is None:
        raw = os.environ.get("HS_HAND_VELOCITY", "").strip()
        velocity = float(raw) if raw else None
    if stiffness is None and damping is None and effort is None and velocity is None:
        return None
    try:
        act = env_cfg.scene.robot.actuators["hands"]
    except (AttributeError, KeyError):
        print("[physics] HS_HAND_STIFFNESS set but robot has no 'hands' actuator group -- ignored")
        return None
    old = (getattr(act, "stiffness", None), getattr(act, "damping", None),
           getattr(act, "effort_limit_sim", None), getattr(act, "velocity_limit_sim", None))
    if stiffness is not None:
        act.stiffness = stiffness
    if damping is not None:
        act.damping = damping
    if effort is not None:
        act.effort_limit_sim = effort
    if velocity is not None:
        act.velocity_limit_sim = velocity
    new = (act.stiffness, act.damping,
           getattr(act, "effort_limit_sim", None), getattr(act, "velocity_limit_sim", None))
    print(f"[physics] HS_HAND (stiffness, damping, effort, velocity): {old} -> {new}")
    return new
