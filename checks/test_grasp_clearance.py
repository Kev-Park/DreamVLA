import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from cluster.motion_pipeline.fit_grasp_clearance import align, held, bounded_drive


class TestGraspClearance(unittest.TestCase):
    def test_bounded_edit_preserves_existing_preclamp_values(self):
        ref=np.array([[1.003,-1.05,.7,.1],[.89,-.4,.2,.5]])
        dx=np.array([[0.,-.1,.5,0.],[.2,-.7,0.,-.3]])
        cmd=bounded_drive(ref,dx,-np.ones(4),np.ones(4))
        np.testing.assert_allclose(cmd,[[1.003,-1.05,1.,.1],[1.,-1.,.2,.2]])
        np.testing.assert_array_equal(bounded_drive(ref,dx*0.,-1.,1.),ref)

    def test_plane_and_inverted_hinge(self):
        world=Rotation.from_rotvec([.2,-1.,.4]).as_matrix()
        n=world[:,1]
        axis=world@Rotation.from_rotvec([0.,0.,.09]).as_matrix()[:,1]
        hole=np.array([.2,-.5,.3])
        anchor=hole+.009*axis+.04*np.cross(axis,world[:,2])
        wrist=hole+np.array([.12,.14,.085])
        rot=Rotation.from_rotvec([1.,.7,-1.1]).as_matrix()
        for sense in (1.,-1.):
            p,r=align(wrist,rot,anchor,axis*sense,hole,n,.0001)
            D=r@rot.T
            np.testing.assert_allclose(D@axis,n,atol=1.e-9)
            center=p+D@(anchor-wrist)+n*.0001
            self.assertAlmostEqual(float(n@(center-hole)),0.)
            self.assertTrue(np.linalg.norm(p-wrist)<.04)

    def test_shared_path(self):
        obj=np.zeros((6,7))
        obj[:,:3]=np.arange(18).reshape(6,3)*.01
        obj[:,[4,5,6,3]]=Rotation.from_rotvec(np.arange(6)[:,None]*[0.,0.,.12]).as_quat()
        wrists=np.linspace([[-.2,.1,.0],[.2,.1,.0]],[[-.34,.35,.2],[.34,.35,.2]],6)
        rot=np.broadcast_to(np.eye(3),(6,2,3,3))
        p,r=held(wrists,rot,obj,0,1.)
        np.testing.assert_allclose(p.mean(1),wrists.mean(1),atol=1.e-10)
        np.testing.assert_allclose(p[:,1]-p[:,0],r[:,1,:,0]*.4)
        np.testing.assert_allclose(p[0],wrists[0],atol=1.e-10)
        np.testing.assert_allclose(r[:,0],r[:,1])
