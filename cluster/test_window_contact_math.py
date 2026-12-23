"""Small deterministic unit tests for the horizon and linear algebra, no simulator."""
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.sparse import csr_matrix
from window_contact_ik import Horizon, WindowRepair, blend_row, constrained_increment, intervals, metric


class LinearContact(WindowRepair):
    """One scalar kinematic DOF with a known planar lower bound."""
    def __init__(self, target):
        self.N=len(target)
        self.parent=np.zeros((self.N,8))
        self.parent[:,3]=1.
        self.target=target
        self.h=Horizon()
        self.logs=[]

    def channels(self,hits):
        self.cols=np.array([7])
        self.scale=np.array([.2])
        self.k=1
        self.lower=False
        self.lo,self.hi=np.array([-.5]),np.array([.5])
        self.labels=['linear']

    def scan(self,x,stride,begin=0,end=None):
        stop=len(x) if end is None else end
        return [(i,float(self.target[i]-x[i,7]),0,1) for i in range(begin,stop)
                if self.target[i]-x[i,7]>1e-6]

    def system(self,x,start,end,subdiv,escape):
        hits=self.scan(x,1,start,end)
        rows=[i-start for i,*_ in hits]
        J=csr_matrix((np.ones(len(hits))*12,(range(len(hits)),rows)),shape=(len(hits),end-start))
        return J,np.array([(d+.0012)*12 for _,d,*_ in hits]),hits,0.

    def foot_error(self,x,first,stop):
        return 0.,0.

    def stats(self,hits):
        return len(hits)


class WindowTests(unittest.TestCase):
    def test_stop_redistributes_coupled_increment(self):
        lhs=csr_matrix([[1.01,1.],[1.,1.01]])
        x=constrained_increment(lhs,np.ones(2),np.array([-1.,-1.]),np.array([0.,2.]))
        np.testing.assert_allclose(x,[0.,1/1.01])

    def test_overlaps(self):
        h=Horizon()
        for N in (2,64,65,127,297):
            spans=list(h.spans(1,N))
            self.assertEqual([j for a,b,c in spans for j in range(a,c)],list(range(1,N)))
            for (a,b,c),(s,t,u) in zip(spans,spans[1:]):
                self.assertEqual(c,s)
                self.assertEqual(b-s,h.lookahead)

    def test_interval_and_quat(self):
        self.assertEqual(intervals([31,32.5,87.5],100,5),[[26,39],[82,94]])
        a=np.array([0.,0,0,1,0,0,0,0])
        b=np.array([1.,0,0,-1,0,0,0,.2])
        np.testing.assert_allclose(blend_row(a,b,.25),[.25,0,0,1,0,0,0,.05])

    def test_metric(self):
        q=np.random.default_rng(3).normal(size=(12,2))
        z=q*np.array([1.,.3])
        expected=sum(w*np.sum(np.diff(z,n=k,axis=0)**2) for k,w in enumerate([1,18,160,520]))
        self.assertAlmostEqual(float(q.ravel()@(metric(len(q),[1.,.3])@q.ravel())),expected)

    def test_midpoint_jacobian_and_normal_sign(self):
        # Analytic pair where geom 1 is fixed. At the halfway sample each
        # adjacent translation must contribute half of the separation rate.
        model=LinearContact(np.zeros(4))
        model.channels([])
        model.m=SimpleNamespace(geom_bodyid=[0,1])
        model.kinds=['object','robot']
        def pose(x,i,u):
            model.pair=(i,u)
        model.pose=pose
        model.point_jac=lambda body,point:np.array([[float(body)],[0.],[0.]])
        for key,sign in [((0,1),1),((1,0),-1)]:
            model.contacts=lambda:{key:(.01,np.zeros(3),np.array([sign,0.,0.]))} if model.pair==(1,.5) else {}
            A,b,hits,_=WindowRepair.system(model,model.parent,1,4,2,False)
            np.testing.assert_allclose(A.toarray(),[[4.,4.,0.]])
            np.testing.assert_allclose(b,[.0112*8])
            self.assertEqual(hits[0][0],1.5)

    def test_clean_unchanged(self):
        model=LinearContact(np.zeros(80))
        x,report=model.run()
        np.testing.assert_array_equal(x,model.parent)
        self.assertEqual(report['windows'],[])

    def test_cross_boundary_correction(self):
        target=np.full(148,-1.)
        target[37:112]=.06
        model=LinearContact(target)
        x,log=model.run()
        self.assertEqual(log['residual'],0)
        self.assertGreater(len(log['windows'][0]['windows']),1)
        np.testing.assert_array_equal(x[:19],model.parent[:19])
        np.testing.assert_array_equal(x[130:],model.parent[130:])
        self.assertLess(abs(np.diff(x[:,7])).max(),.025)
        self.assertLess(abs(np.diff(x[:,7],n=3)).max(),.012)

    def test_unreachable_reported(self):
        target=np.full(27,-1.)
        target[13]=1.
        x,log=LinearContact(target).run()
        self.assertEqual(log['residual'],1)
        self.assertLessEqual(float(x[:,7].max()),.5)


if __name__=='__main__':
    unittest.main()
