"""Proposal constraints, interpolation and contact clustering on small fixtures."""
import unittest

import numpy as np
import torch

from cluster.motion_pipeline.arm_reference_bank import interpolate
from cluster.motion_pipeline.prepare_load_relief import clusters, bound_delta, propose


class TestArmProposals(unittest.TestCase):
    def test_separate_link_and_time(self):
        d = np.zeros((101,4))
        d[[14,15,16,80],2] = [.003,.005,.004,.006]
        d[15,1] = .0035
        self.assertEqual(clusters(d,.0028,.005), [(15,1),(15,2),(80,2)])

    def test_velocity_saturated_endpoint_is_not_modified(self):
        x = np.arange(13)[:,None]*np.array([.24,-.24])
        u = np.full_like(x,.04)
        u[[0,-1]] = 0.
        y = bound_delta(x,u,np.full(2,-4.),np.full(2,4.))
        np.testing.assert_allclose(y,0.,atol=1.e-12)

    def test_motion_library_order_and_row_selection(self):
        values = torch.randn(4,7,29)
        rows = torch.arange(4)
        i = torch.tensor([2,0,1,5])
        u = torch.tensor([.3,.45,.8,1.])
        result = interpolate(values,rows,i,i+1,u)
        target = torch.stack([(1.-f)*values[k,t]+f*values[k,t+1] for k,(t,f) in enumerate(zip(i,u))])
        self.assertTrue(torch.equal(result,target))

    def test_direction_immutable_prefix_and_limit(self):
        q = np.zeros((61,29))
        g = np.zeros(29)
        g[-1] = -.15
        t = np.arange(61)/30
        r = propose(q,t,["hip"]*28+["right_wrist_yaw"],np.tile([-.01,.01],(29,1)),
                    [dict(time_s=1.,jacobian_m_per_rad=g,sdk_depth_m=.005)],
                    dict(halfwidth_s=.25,scale=1.,proximal=.1))
        np.testing.assert_array_equal(r[abs(t-1.)>.25],0.)
        np.testing.assert_array_equal(r[:,:28],0.)
        self.assertAlmostEqual(r[30,-1],-.01)
        self.assertGreater(g@r[30],0.)
