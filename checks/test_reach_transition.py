"""Offline checks for approach joins and protected grasp intervals."""
import unittest

import numpy as np

from cluster.motion_pipeline.refit_contact_transition import join_prior


class ReachTransitionTest(unittest.TestCase):
    def test_spread_position_jump_and_keep_all_contact_samples(self):
        t = np.arange(91)/30.
        q = np.zeros((len(t), 2, 3))
        q[50:, 0, 1] = .075
        q[50:, 1, 1] = -.095
        q[51:, :, 0] = (t[51:]-t[50])[:, None] * .17
        result = join_prior(t, q, 50, {})
        np.testing.assert_array_equal(result[:30], q[:30])
        np.testing.assert_array_equal(result[50:], q[50:])
        self.assertLess(np.max(abs(np.diff(result[:51], axis=0))), .01)
        np.testing.assert_array_equal(join_prior(t, q, None, {}), q)

    def test_visual_progress_is_anchored_in_world_and_equivariant_to_translation(self):
        t = np.arange(100)/30.
        q = np.zeros((len(t), 1, 3))
        q[60:, 0] = [.5, .3, .1]
        spec = dict(approach=[[0., 0., 0.], [.5, .75, .09], [1., 1., 0.]])
        guide = join_prior(t, q, 60, spec)
        np.testing.assert_allclose(guide[30, 0], [.375, .225, .165])
        offset = np.array([-.7, 1.4, .2])
        np.testing.assert_allclose(join_prior(t, q+offset, 60, spec), guide+offset)
        np.testing.assert_array_equal(guide[60:], q[60:])


if __name__ == "__main__":
    unittest.main()
