"""Compare numerical QP settings on one frozen, unqualified body window.

All physical bounds, tasks and exact geometry filters remain identical. Emit
scalar solver evidence only, never a new reference or a training certificate.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import osqp
import mujoco as mj

from .reference_diagnostics import RegisteredModel, digest
from .supported_carry_clearance import SupportedCarryProblem
from .sparse_window_projection import project


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('assets', 'worker', 'checkpoint', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--center', type=int, required=True)
    p.add_argument('--derivatives-only', action='store_true',
                   help='Check signed-distance derivatives without running QPs')
    a = p.parse_args()
    receipt = json.loads(a.checkpoint.with_suffix('.json').read_text())
    c = copy.deepcopy(receipt['reference_metadata'])
    refs = Path(json.loads(a.assets.read_text())['reference_dir'])
    model = RegisteredModel(refs, c)
    clock, _, objects, names = model.load()
    with np.load(a.worker/'states'/(c['clip']+'_candidate.npz')) as z:
        parent = z['qpos'].copy()
    with np.load(c['grasp_motion_targets']['path']) as z:
        parent[:, 36:] = z['finger_physical_target']
    with np.load(a.checkpoint) as z:
        np.testing.assert_array_equal(clock, z['time'])
        state = z['qpos'].copy()
    checkpoint_hash = digest(a.checkpoint)
    assert checkpoint_hash == receipt['state_sha256'], 'Checkpoint changed during read; retry'
    probe = SupportedCarryProblem(model, parent, objects, names, 1,
                                  None, a.output.parent, parent.copy())
    probe.model.pose(state[a.center], objects[a.center], names)
    contacts = sorted([(float(c.dist), int(c.geom1), int(c.geom2))
                       for c in probe.d.contact if c.dist < -.001])[:6]
    gradients = []
    for depth, ga, gb in contacts:
        model.pose(state[a.center], objects[a.center], names, collisions=False)
        gap, analytic = probe.gap_gradient(ga, gb)
        numeric = np.zeros(probe.k)
        for j, coordinate in enumerate(probe.indices):
            values = []
            for sign in [-1., 1.]:
                row = state[a.center].copy()
                row[coordinate] += sign * 1e-6
                model.pose(row, objects[a.center], names, collisions=False)
                values.append(mj.mj_geomDistance(model.m, model.d, ga, gb, .35, None))
            numeric[j] = (values[1]-values[0])/2e-6
        item = dict(geoms=[model.m.geom(g).name for g in [ga, gb]],
                    signed_gap_m=gap, contact_depth_m=depth,
                    maximum_derivative_error=float(abs(analytic-numeric).max()),
                    cosine=float(analytic@numeric/max(1e-20, np.linalg.norm(analytic)*np.linalg.norm(numeric))),
                    analytic=analytic.tolist(), numeric=numeric.tolist())
        gradients.append(item)
        print('GAP_JACOBIAN', item['geoms'], item['maximum_derivative_error'],
              item['cosine'], flush=True)
    original = osqp.OSQP
    settings = [
        ('current', {}),
        ('scaled_rho1', dict(rho=1., scaling=50, adaptive_rho_interval=25,
                             scaled_termination=True, max_iter=50000)),
        ('scaled_rho10', dict(rho=10., scaling=50, adaptive_rho_interval=25,
                              scaled_termination=True, max_iter=50000)),
    ]
    if a.derivatives_only:
        settings = []
    results = []
    for label, overrides in settings:
        class ConfiguredSolver(original):
            def setup(self, *args, **kwargs):
                kwargs.update(overrides)
                return super().setup(*args, **kwargs)
        osqp.OSQP = ConfiguredSolver
        problem = SupportedCarryProblem(model, parent, objects, names, 1,
                                        None, a.output.parent, parent.copy())
        problem.add_dense(state)
        problem.add_collisions(state)
        result = project(problem, state.copy(), a.center, 8)
        results.append(dict(label=label, settings=overrides, result=result))
        print('WINDOW_SOLVER', label, result['before'], result['after'],
              result['accepted'], flush=True)
    osqp.OSQP = original
    a.output.write_text(json.dumps(dict(
        complete=True, checkpoint_sha256=checkpoint_hash,
        center=a.center, results=results, references_exported=False,
        gap_derivative_checks=gradients,
        physical_constraints_unchanged=True, training_gate_passed=False), indent=2))


if __name__ == '__main__':
    main()
