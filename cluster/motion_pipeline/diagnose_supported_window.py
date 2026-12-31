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

from .reference_diagnostics import RegisteredModel, digest
from .supported_carry_clearance import SupportedCarryProblem
from .sparse_window_projection import project


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('assets', 'worker', 'checkpoint', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--center', type=int, required=True)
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
    original = osqp.OSQP
    settings = [
        ('current', {}),
        ('scaled_rho1', dict(rho=1., scaling=50, adaptive_rho_interval=25,
                             scaled_termination=True, max_iter=50000)),
        ('scaled_rho10', dict(rho=10., scaling=50, adaptive_rho_interval=25,
                              scaled_termination=True, max_iter=50000)),
    ]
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
        physical_constraints_unchanged=True, training_gate_passed=False), indent=2))


if __name__ == '__main__':
    main()
