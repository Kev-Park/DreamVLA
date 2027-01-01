import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from cluster.motion_pipeline.prepare_setdown import landing


class LandingTest(unittest.TestCase):
    def test_static_hold_and_outward_clearance_in_rotated_frame(self):
        t = np.arange(-30,72)/30
        yaw = Rotation.from_euler('z', 47., degrees=True)
        x = np.broadcast_to(yaw.apply([[.14,0.,.18],[-.14,0.,.18]]), (len(t),2,3))
        R = np.broadcast_to(yaw.as_matrix(), (len(t),2,3,3))
        obj = np.zeros((len(t),7))
        obj[:,3:] = yaw.as_quat()[[3,0,1,2]]
        spec = dict(anchor_s=-.4,hold_s=.2,return_s=.6,lift_m=.04,
                    outward_interval_s=[.1,.5,1.,1.8],clearance_interval_s=[.6,.9,1.1,2.])
        p, r = landing(t,obj,obj[-1],x,R,spec,0.,0.,.02,1.)
        np.testing.assert_allclose(r,R,atol=1.e-11)
        np.testing.assert_allclose(p[t<=0.],x[t<=0.],atol=1.e-11)
        np.testing.assert_allclose(p[t>=2.],x[t>=2.],atol=1.e-11)
        np.testing.assert_allclose(yaw.inv().apply(p[t==1.][0]),
            [[.16,0.,.22],[-.16,0.,.22]],atol=1.e-11)
