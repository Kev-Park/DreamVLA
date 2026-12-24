import unittest
import tempfile
from pathlib import Path

import numpy as np

from cluster.motion_pipeline.combined import check_object, is_tabletop, needs_retry, score


class CombinedTests(unittest.TestCase):
    def test_support_selects_table_route_only_for_table_bottles(self):
        report = dict(hands=['right'], stages={'refined': {'tabletop': {
            'samples': [[.0003, .0003, .08]] * 5}}})
        self.assertTrue(is_tabletop(report))
        report['hands'] = ['left', 'right']
        self.assertFalse(is_tabletop(report))
        report['hands'] = ['right']
        report['stages']['refined']['tabletop']['samples'] = [[.32, -.60, -.07]] * 5
        self.assertFalse(is_tabletop(report))

    def test_retry_requires_a_miss_and_arm_residual(self):
        arm = dict(arm_only=True, peak_m=.03)
        r = dict(pelvis_pivot=dict(history=[arm]))
        self.assertFalse(needs_retry(r, dict(near=12, pair=12, static=12, moving=12)))
        self.assertTrue(needs_retry(r, dict(near=11, pair=11, static=8, moving=12)))
        self.assertTrue(needs_retry(r, dict(near=12, pair=12, static=8, moving=12)))
        arm['peak_m'] = .001
        self.assertFalse(needs_retry(r, dict(near=11, pair=11, static=8, moving=12)))

    def test_collisions_disqualify_a_better_contact_score(self):
        def attempt(clear, pair):
            return dict(clear=clear, summary=dict(pair=pair, static=10, near=11, p95_drift_mm=1.))
        self.assertGreater(score(attempt(True, 10)), score(attempt(False, 11)))

    def test_supported_digit_pairs_outrank_nearby_fingers(self):
        def item(pair, static, supported, drift):
            return dict(clear=True, supported_pairs=supported, jerk=10,
                        summary=dict(pair=pair, static=static, near=12, p95_drift_mm=drift))
        old = item(12, 10, 10, 8)
        self.assertGreater(score(old), score(item(12, 9, 9, 2)))
        self.assertGreater(score(item(11, 11, 11, 9)), score(old))
        self.assertGreater(score(old), score(item(12, 10, 10, 20)))
        self.assertEqual(max([old, dict(old)], key=score), old)

    def test_changed_object_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            a = dict(position=np.zeros((2,3)), quaternion_wxyz=[[1,0,0,0]]*2, time=[0,1/30])
            np.savez(folder/'source.npz', **a)
            np.savez(folder/'object_world.npz', **a)
            check_object(folder/'source.npz', folder)
            a['position'][1, 1] += .00001
            np.savez(folder/'object_world.npz', **a)
            with self.assertRaises(AssertionError):
                check_object(folder/'source.npz', folder)
