import unittest
from cluster.motion_pipeline.audit_pickup_repeats import cases_for_repeats


def example():
    rows=[dict(clip="example",env_id=i,data=f"r{i}.npz",reference_sha256="one",
               profile=dict(label=str(i),parameters=[0.]*8,playback_rate=1.)) for i in range(3)]
    return dict(complete=True,policy_evaluated=False,body_prescribed=True,cases=rows)


class TestRepeats(unittest.TestCase):
    def test_ignore_label_only(self):
        self.assertEqual(len(cases_for_repeats(example(),"example")),3)
        d=example()
        d["cases"][1]["profile"]["parameters"][2]=.01
        with self.assertRaises(ValueError):
            cases_for_repeats(d,"example")

    def test_reject_diagnostic_and_duplicate(self):
        for flag in ("unmaterialized_finger_reference_variants","unmaterialized_arm_reference_variants",
                     "diagnostic_body_feedback","policy_evaluated"):
            d=example()
            d[flag]=True
            with self.assertRaises(ValueError):
                cases_for_repeats(d,"example")
        d=example()
        d["cases"][1]["data"]="r0.npz"
        with self.assertRaises(ValueError):
            cases_for_repeats(d,"example")
