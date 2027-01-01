"""Release controls must preserve their source outside a bounded window."""
import unittest
import numpy as np
from cluster.motion_pipeline.prepare_load_transfer import retime, supported_targets


class TestTransfer(unittest.TestCase):
    def test_monotone_mapped_clock_and_unchanged_exterior(self):
        t=np.arange(151)/30
        q=np.stack([t]*14,-1)
        for dt in [-.055,0.,.125]:
            r=retime(t,q,2.,dt)
            lock=abs(t-2.)>=.88
            np.testing.assert_array_equal(q[lock],r[lock])
            self.assertGreater(np.diff(r,axis=0).min(),0.)

    def test_static_pair(self):
        t=np.arange(91)/30
        q=np.zeros((91,2,3));q[:,0,0]=.4
        orient=np.tile(np.eye(3),(91,2,1,1))
        p,o=supported_targets(t,1.,q,orient,.06,.008,.04,.3)
        np.testing.assert_allclose(o,orient,atol=1.e-12)
        np.testing.assert_allclose(p[:,0]-p[:,1],q[:,0]-q[:,1],atol=1.e-12)
        self.assertAlmostEqual(p[30,0,2],.008)
