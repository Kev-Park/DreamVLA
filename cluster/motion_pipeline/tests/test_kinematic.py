import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cluster.motion_pipeline.kinematic import FILES, resolve, moving_frames
from cluster.motion_pipeline.source_view import project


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
