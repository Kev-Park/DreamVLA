import unittest

import numpy as np
from scipy import sparse as sp
from cluster.motion_pipeline.support_grip_path import support_bounds, project, bound_step
from cluster.motion_pipeline.refit_contact_transition import intervals


class SupportProjection(unittest.TestCase):
    def test_coupled_increment(self):
        # One saturated endpoint forces the solver to use both neighbours.
        x=np.zeros((3,2))
        v=np.array([.01,.1])
        y=bound_step(sp.eye(6),np.array([0.,0.,1.,1.,0.,0.]),intervals(3,2)[0],
                     -np.ones_like(x),np.ones_like(x),x,v,sp.diags([8.,1.]*3))
        np.testing.assert_allclose(y[[0,2]],np.tile((1.-v)/3,(2,1)),atol=2.e-5)
        np.testing.assert_allclose(y[1],(1.+2*v)/3,atol=2.e-5)

    def test_fixed_ends(self):
        q=np.zeros((11,2))
        q[-1,1]=.05
        rate=np.array([.1,.02])
        lo,hi=support_bounds(q,(-np.ones_like(q),np.ones_like(q)),rate,np.arange(11)%10>0)
        y=project(np.tile([1.,-1.],(11,1)),lo,hi,rate)
        np.testing.assert_allclose(y[[0,-1]],q[[0,-1]],atol=1.e-8)
        self.assertTrue((abs(np.diff(y,axis=0))<=rate+1.e-8).all())
        self.assertAlmostEqual(y[:,0].max(),.5)
        D=intervals(11,2)[0]
        np.testing.assert_allclose((D@y.ravel()).reshape(-1,2),np.diff(y,axis=0))

    def test_infeasible_boundary(self):
        q=np.array([[0.],[0.],[1.]])
        with self.assertRaises(ValueError):
            support_bounds(q,(-np.ones_like(q),np.ones_like(q)),np.array([.2]),np.array([False,True,False]))

    def test_hold_unedited_frames(self):
        rand=np.random.default_rng(765)
        q=np.cumsum(rand.uniform(-.006,.006,size=(90,4)),axis=0)
        rate=np.array([.01,.01,.01,.1])
        edits=rand.random(len(q))>.2
        lo,hi=support_bounds(q,(q-.08,q+.08),rate,edits)
        y=project(rand.normal(size=q.shape),lo,hi,rate)
        np.testing.assert_allclose(q[~edits],y[~edits],atol=1.e-8)
        self.assertTrue((abs(np.diff(y,axis=0))<=rate+1.e-8).all())
        self.assertTrue((abs(q-y)<=.08+1.e-8).all())
