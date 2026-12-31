import numpy as np
from scipy.spatial.transform import Rotation
from cluster.motion_pipeline.contact_pivot_patch import forward_points,inverse_object_query


def test_inverse_query_matches_forward_hand_relative_geometry():
    basis=Rotation.from_euler('xyz',[.3,-.4,.7]).as_matrix()
    obj=np.r_[[1.,-2.,.6],Rotation.from_matrix(basis).as_quat()[[3,0,1,2]]]
    pivot=np.array([.9,-1.8,.7]);points=np.array([[.8,-1.8,.75],[.91,-1.85,.62]])
    rotation=np.array([.06,-.04,.03]);shift=np.array([.001,-.002,.0005])
    moved=forward_points(points,pivot,basis,rotation,shift)
    query=inverse_object_query(obj,pivot,basis,rotation,shift)
    query_basis=Rotation.from_quat(query[[4,5,6,3]]).as_matrix()
    np.testing.assert_allclose((moved-obj[:3])@basis,(points-query[:3])@query_basis,atol=1e-12)


def test_identity_and_rotation_pivot_are_fixed():
    basis=Rotation.from_euler('xyz',[.2,.1,-.3]).as_matrix();pivot=np.array([1.,2.,3.])
    point=np.array([.5,.7,.9]);rotvec=np.array([.05,.04,-.01]);shift=np.zeros(3)
    np.testing.assert_allclose(forward_points(pivot,pivot,basis,rotvec,shift),pivot,atol=1e-12)
    np.testing.assert_allclose(forward_points(point,pivot,basis,rotvec,shift,0.),point,atol=1e-12)
