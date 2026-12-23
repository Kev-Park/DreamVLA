import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cluster.motion_pipeline.kinematic import FILES, resolve, moving_frames
from cluster.motion_pipeline.source_view import project
from cluster.motion_pipeline.grasp import digit_pair, lean_about_hips, ramp, shortlist


class GraspTests(unittest.TestCase):
    def test_single_tilt_sweep_and_low_tilt_fallback(self):
        rows=[(k,None,None,None,None,None,.55) for k in range(7)]
        self.assertEqual(shortlist(rows[::-1]),rows[:4])
        extra=(8,None,None,None,None,None,0.)
        self.assertEqual(shortlist(rows+[extra]),rows[:4]+[extra])
        with self.assertRaises(ValueError):
            shortlist([])

    def test_wrist_and_single_digit_do_not_count(self):
        gaps=dict(other=.0001,thumb=.003,middle=.001,index=.005)
        self.assertFalse(digit_pair(gaps))
        gaps['thumb']=.002
        self.assertTrue(digit_pair(gaps))
        gaps['middle']=.003
        self.assertFalse(digit_pair(gaps))
        gaps['index']=.001
        self.assertTrue(digit_pair(gaps))

    def test_entry_is_bounded_and_monotone(self):
        y=ramp(np.linspace(-1,2,100))
        self.assertEqual(y[0],0.)
        self.assertEqual(y[-1],1.)
        self.assertTrue(np.all(np.diff(y)>=-1.e-12))

    def test_hip_pivot_preserves_both_leg_frames(self):
        from scipy.spatial.transform import Rotation
        a=np.array([-.14,0.,.17])
        base=np.zeros((len(a),9))
        base[:,[4,5,6,3]]=Rotation.from_euler('xyz',[.1,.3,.8]).as_quat()
        base[:,7:]=[-.2,.04]
        base[:,:3]=[.34,.2,.7]
        pivot=np.array([.05,0.,-.1])
        corrected=base.copy()
        lean_about_hips(corrected,base,a,[7,8],pivot)
        def leg_pose(q,j):
            R=Rotation.from_quat(q[:,[4,5,6,3]])
            origin=q[:,:3]+R.apply(pivot+[0.,.10 if j==7 else -.10,0.])
            rotation=R*Rotation.from_euler('y',q[:,j])
            return np.column_stack([origin,rotation.as_rotvec()])
        for j in [7,8]:
            np.testing.assert_allclose(leg_pose(base,j),leg_pose(corrected,j),atol=1e-12)


class CaptureTests(unittest.TestCase):
    def setUp(self):
        base = tempfile.TemporaryDirectory()
        self.addCleanup(base.cleanup)
        self.path = Path(base.name)/'capture.json'
        self.spec = dict(schema_version=2, name='study', clip='clip', hands=['right'])
        for key in FILES:
            self.spec[key] = key
            f = self.path.parent/key
            if key == 'scene':
                f.mkdir()
            else:
                f.touch()

    def read(self):
        self.path.write_text(json.dumps(self.spec))
        return resolve(self.path)

    def test_inputs_relative_to_capture(self):
        self.spec['hands'] = ['left', 'right']
        self.assertEqual(self.read()['object'],self.path.resolve().parent/'object')

    def test_cannot_seed_from_past_trial_or_override_root(self):
        for key in ('seed', 'offset_xy_m'):
            self.spec[key] = 'trial'
            with self.assertRaises(ValueError):
                self.read()
            del self.spec[key]

    def test_unsupported_hand_fails(self):
        self.spec['hands'] = ['left']
        with self.assertRaises(ValueError):
            self.read()

    def test_camera_projection(self):
        points = np.array([[[1.,2.,4.]],[[2.,1.,1.]]])
        single = np.array([[100.,0,610],[0,100.,480],[0,0,1.]])
        K = np.stack([single, single])
        np.testing.assert_allclose(project(points,K),[[[635,530]],[[810,580]]])
        np.testing.assert_allclose(project(points,single),project(points,K))
        with self.assertRaises(ValueError):
            project(-points,K)

    def test_moving_threshold_is_metric(self):
        timeline = np.arange(10)[:,None]/30
        self.assertTrue(moving_frames(timeline*.06).all())
        self.assertFalse(moving_frames(timeline*.04).any())
