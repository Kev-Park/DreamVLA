import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from cluster.motion_pipeline.replay_registered_grip import register,command_clock,blend_rot,rest_correction


class TestRegisteredGrip(unittest.TestCase):
    def test_stationary_registration(self):
        t=np.arange(10,dtype=float)
        obj=np.zeros((len(t),7))
        obj[:,3]=1.
        obj[:,2]=.2+t*.0005
        obj[6:,2]+=.1
        source=obj.copy()
        move=rest_correction(t,obj,[1.,2.,5.,7.])
        np.testing.assert_allclose((obj[:,:3]+move)[2:6,2],.2)
        self.assertAlmostEqual(move[6,2],-.00125)
        np.testing.assert_array_equal(move[7:],0.)
        np.testing.assert_array_equal(source,obj)
        with self.assertRaises(ValueError):
            rest_correction(t,obj,[1.,2.,6.,7.])

    def test_does_not_scale_hand_or_transfer_world_path(self):
        t=np.linspace(0.,1.,11)
        obj=np.zeros((len(t),7))
        obj[:,:3]=t[:,None]*[.34,1.,.45]
        obj[:,3]=1.
        dst=obj.copy()
        dst[:,:3]=[2.,-1.,.1]
        Q=Rotation.from_rotvec(t[:,None]*[0.,0.,1.2])
        dst[:,[4,5,6,3]]=Q.as_quat()
        rel=np.array([[.14,.1,.32],[-.14,.1,.32]])
        wr=obj[:,None,:3]+rel
        orient=np.broadcast_to(np.eye(3),(len(t),2,3,3))
        bounds=np.array([[-.1,-.1,-.2],[.1,.1,.2]])
        a,b,change=register(t,wr,orient,obj,t,dst,bounds,bounds*.98,np.array([[1,0,1],[-1,0,1]]),0.)
        np.testing.assert_allclose(change, np.array([[-.002,0.,-.004],[.002,0.,-.004]]),atol=1.e-9)
        np.testing.assert_allclose(a-dst[:,None,:3],(rel+change)@Q.as_matrix().transpose(0,2,1))
        np.testing.assert_allclose(b[:,0],Q.as_matrix(),atol=1.e-9)
        np.testing.assert_allclose(blend_rot(orient,b,np.zeros(len(t))),orient)
        np.testing.assert_allclose(blend_rot(orient,b,np.ones(len(t))),b,atol=1.e-9)

    def test_clock(self):
        dest=np.arange(11)
        x=command_clock(dest,np.arange(9),[[0,0],[6.,4.],[10.,8.]])
        self.assertEqual(x[6],4.)
        self.assertEqual(x[10],8.)
        with self.assertRaises(AssertionError):
            command_clock(dest,np.arange(9),[[0,0],[6,4],[7,3],[10,8]])
