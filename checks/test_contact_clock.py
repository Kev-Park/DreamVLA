"""Local time maps should preserve the exterior trajectory and alignment."""
import unittest
import numpy as np
from cluster.motion_pipeline.contact_clock import change, time_map, motion_table, recorded_gain


class ContactClockTest(unittest.TestCase):
    def test_registered_gain_is_traced_and_consistent(self):
        record = dict(velocity_feedforward=dict(kd_over_kp_seconds=[.085]*14))
        original = dict(historical_finger_motor_reference=record)
        meta = dict(registered_grip_path=dict(earlier_native_reference_selection=original))
        np.testing.assert_array_equal(recorded_gain(meta),[.085]*14)
        with self.assertRaises(ValueError):
            recorded_gain({})
        meta["finger_motor_reference"] = dict(velocity_feedforward=dict(kd_over_kp_seconds=[.1]*14))
        with self.assertRaises(AssertionError):
            recorded_gain(meta)

    def test_identity_and_stretched_tail(self):
        t = np.arange(151)/30
        q = np.column_stack([t]*3+[np.ones(len(t))]+[t*0.]*3)
        data = dict(time=t,source_video_time_s=.8*t,root_pose_wxyz=q,
                    body_joint_positions=np.tile(t[:,None],(1,29)),
                    finger_joint_positions=np.tile(t[:,None],(1,14)),
                    finger_physical_joint_positions=np.tile(t[:,None],(1,14)),
                    object_pose_wxyz=q.copy(),object_pose_wxyz_extracted_prior=q.copy())
        for n in [0,12,-5]:
            design = dict(windows=[dict(span_s=[1,1.3,2,2.5],frames=n)],damping=n!=0)
            new,ids = change(data,design,np.ones(14)*.09)
            self.assertEqual(ids[-1],150+n)
            self.assertEqual(len(new["time"]),len(t)+n)
            old = motion_table(data)
            now = motion_table(new)
            np.testing.assert_array_equal(now[:30],old[:30])
            np.testing.assert_array_equal(now[-45:],old[-45:])
            np.testing.assert_allclose(.8*new["root_pose_wxyz"][:,0],new["source_video_time_s"])
            self.assertEqual(now.shape,(len(t)+n,57))
            if n == 0:
                np.testing.assert_array_equal(now,old)

    def test_invalid_warp(self):
        t = np.arange(151)/30
        with self.assertRaises(AssertionError):
            time_map(t,[dict(span_s=[1,1.3,2,2.5],frames=-80)])
