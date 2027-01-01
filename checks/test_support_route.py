import unittest
import numpy as np
from cluster.motion_pipeline.refine_supported_route import route


class TestRoute(unittest.TestCase):
    def test_support_shift(self):
        t = np.arange(-60,60)/30
        p = np.broadcast_to([[.125,0.,1.],[-.125,0.,1.]],(len(t),2,3))
        common = dict(interval_s=[-.7,-.3,.3,.8])
        e = np.array([.015,-.003,.008])
        shift = route(t,p,e,dict(**common,kind="reach",gain=1.))
        np.testing.assert_allclose(shift[30:31],0.)
        np.testing.assert_allclose(shift[60,0],[.015,-.003,0.])
        np.testing.assert_allclose(shift[:,0],shift[:,1])
        np.testing.assert_array_equal(e,[.015,-.003,.008])
        apart = route(t,p,e,dict(**common,kind="apart",distance_m=.014))
        np.testing.assert_allclose(apart[:,0],-apart[:,1])
        np.testing.assert_allclose(apart[60,0],[.014,0.,0.])
