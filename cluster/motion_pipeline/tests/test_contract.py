import copy
import json
from pathlib import Path
import tempfile
import unittest
from cluster.motion_pipeline.spec import load, decision


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.base = json.loads((Path(__file__).parents[1]/'specs/clip03.json').read_text())

    def parse(self, value):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'spec.json'; p.write_text(json.dumps(value))
            return load(p)

    def test_unreviewed_root_change_rejected(self):
        self.base['adjustments']['root_translation_m'] = [.1,0,0]
        with self.assertRaisesRegex(ValueError, 'separately evidenced'): self.parse(self.base)

    def test_agent_cannot_change_acceptance_tolerance(self):
        self.base['adjustments']['penetration_tolerance_m'] = .05
        with self.assertRaisesRegex(ValueError, 'documented adjustment'): self.parse(self.base)

    def test_grasp_without_evidence_rejected(self):
        self.base['anchors'][-1]['cue'] = None
        with self.assertRaisesRegex(ValueError, 'contact evidence'): self.parse(self.base)

    def test_collision_priority_keeps_acceptance_policy_separate(self):
        self.base['adjustments']['collision_priority_scale'] = 250
        self.assertEqual(self.parse(self.base)['adjustments']['collision_priority_scale'],250)
        self.base['adjustments']['collision_priority_scale'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'priority scale'): self.parse(self.base)

    def test_passing_geometry_never_implies_execution(self):
        result = decision(dict(preflight=dict(passed=True),metrics=dict(maximum_penetration_m=0.,maximum_anchor_error_m=0.,maximum_joint_change_rad=.01)))
        self.assertIn('dynamics and playback gates remain', result)

    def test_collision_failure_has_priority_over_fidelity(self):
        result = decision(dict(preflight=dict(passed=True),metrics=dict(maximum_penetration_m=.02,maximum_anchor_error_m=.1,maximum_joint_change_rad=1.)))
        self.assertTrue(result.startswith('collision_failure'))


if __name__ == '__main__': unittest.main()
