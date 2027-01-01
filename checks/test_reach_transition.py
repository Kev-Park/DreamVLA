"""Offline checks for approach joins and protected grasp intervals."""
import unittest

import numpy as np

from cluster.motion_pipeline.refit_contact_transition import join_prior, released_guide, route_seed


class ReachTransitionTest(unittest.TestCase):
    def test_released_route_seed_retains_turn_and_removes_pause(self):
        t = np.linspace(0., 1., 101)
        wrist = np.zeros((len(t), 2, 3))
        guide = wrist.copy()
        guide[:,0,0] = t
        wrist[:,0,0] = np.maximum(0., 2*t-1.)
        q = np.column_stack((wrist[:,0,0], np.sin(np.pi*wrist[:,0,0])))
        new = route_seed(t,wrist,guide,q)
        np.testing.assert_array_equal(new[[0,-1]],q[[0,-1]])
        self.assertGreater(new[50,0],.4)
        self.assertGreater(new[:,1].max(),.99)
        self.assertTrue((np.diff(new[:,0])>=0.).all())
        np.testing.assert_allclose(new,route_seed(t,wrist+.4,guide-.7,q),atol=1.e-10)
        np.testing.assert_allclose(q,route_seed(t,wrist*0.,guide*0.,q))

    def test_withdrawal_does_not_change_the_loaded_motion(self):
        t = np.arange(121)/30.
        p = np.zeros((121, 2, 3))
        p[:31, :, 1] = .5
        p[62, :, 0] = .3
        marks = [[0, 0, 0], [.5, .5, .09], [1, 1, 0]]
        dst = released_guide(t, p, 30, 110, marks)
        np.testing.assert_array_equal(dst[:31], p[:31])
        np.testing.assert_array_equal(dst[110:], p[110:])
        np.testing.assert_allclose(dst[70, 0], [0., .25, .09])
        self.assertLess(abs(np.diff(dst, axis=0)).max(), .01)
        with self.assertRaises(ValueError):
            released_guide(t, p, 30, 110, [*marks[:2], [.7, .4, 0], marks[-1]])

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
