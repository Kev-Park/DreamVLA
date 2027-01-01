import unittest
import numpy as np
from cluster.motion_pipeline.prepare_exit_corridor import exit_offset
from cluster.motion_pipeline.freeze_contact_proposal import resample
from cluster.motion_pipeline.prepare_pressure_update import components


class TestReplays(unittest.TestCase):
    def test_locked_corridor(self):
        spec=dict(clearance_interval_s=[.5,1.,1.3,1.8],clearance_m=.06)
        times=np.array([-1.,-.1,1.1,2.])
        delta=exit_offset(times,spec,np.array([.01,0.,0.]),.4,.005)
        np.testing.assert_allclose(delta[[0,3]],0.)
        self.assertAlmostEqual(delta[2,2],.06)
        self.assertAlmostEqual(delta[1,0],.004)

    def test_opposing_normals_stay_separate(self):
        names=["hip"]*28+["wrist_pitch"]
        events=[dict(link="digit",time_s=1.+k*.6,jacobian_m_per_rad=[0.]*28+[x],sdk_depth_m=.004)
                for k,x in enumerate([.2,.18,-.19])]
        t=np.arange(121)/30
        a=components(t,names,events,.0,.22)
        self.assertEqual(len(a),2)
        self.assertGreater(a[0,30,-1],0.)
        self.assertLess(a[1,66,-1],0.)
        np.testing.assert_array_equal(a[:,0],0.)

    def test_freeze_on_the_same_clock(self):
        t=np.arange(201)/200
        q=np.stack([t,2*t],1)
        np.testing.assert_allclose(resample(t,t,q),q)
        with self.assertRaises(AssertionError):
            resample(t+.1,t,q)
