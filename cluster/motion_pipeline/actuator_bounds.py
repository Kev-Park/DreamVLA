"""Preserve native asymmetric effort bounds without modifying vendored AnyTO."""
import numpy as np


def apply_native_force_ranges(compiled, body_name, ranges):
    body = next(b for b in compiled.spec.bodies if b.name == body_name)
    robot = body.robot
    if body.mirror_subspace:
        raise ValueError('Native asymmetric actuator bounds require unreduced joint coordinates')
    unknown = set(ranges)-set(robot.names)
    if unknown:
        raise ValueError(f'Unknown native actuator joints: {sorted(unknown)}')
    lower = -robot.tau_max.copy(); upper = robot.tau_max.copy()
    for i, name in enumerate(robot.names):
        if name in ranges:
            lo, hi = ranges[name]
            if not np.isfinite([lo, hi]).all() or lo > hi:
                raise ValueError(f'Invalid actuator interval: {name}')
            lower[i] = max(lower[i], lo); upper[i] = min(upper[i], hi)
    if np.any(robot.tau_max <= 0) or np.any(lower > upper):
        raise ValueError('Invalid actuator scale or empty effort intersection')
    count = 0
    for phase in compiled.phases:
        if body_name not in phase['bodies']:
            continue
        for key in ('Un', 'Um'):
            indices = phase['bodies'][body_name][key]
            compiled.nlp.bound(indices, (lower/robot.tau_max)[:, None],
                               (upper/robot.tau_max)[:, None])
            count += indices.size
    return dict(body=body_name, bounded_variables=count,
                native_ranges_preserved=True, lower_Nm=lower.tolist(), upper_Nm=upper.tolist(),
                note='Intersects existing AnyTO motor margins; never widens an existing bound.')
