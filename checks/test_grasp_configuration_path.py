"""The acquisition planner must route a blocked interpolation and retain bounds."""
import numpy as np
from cluster.motion_pipeline.grasp_configuration_path import connect,sample


def test_checked_path_routes_around_obstacle():
    valid=lambda x:np.linalg.norm(x)>.4
    path,report=connect([-1.,0.],[1.,0.],valid,[-1.3,-1.3],[1.3,1.3],[1.,1.],budget=600)
    np.testing.assert_array_equal(path[0],[-1.,0.]);np.testing.assert_array_equal(path[-1],[1.,0.])
    assert len(path)>2 and report['nodes']>2
    assert (path>=-1.3).all() and (path<=1.3).all()
    for a,b in zip(path[:-1],path[1:]):
        points=np.linspace(a,b,1001)
        assert np.linalg.norm(points,axis=1).min()>.399


def test_segment_sampler_preserves_endpoints_without_corner_overshoot():
    path=np.array([[0.,0.,0.,0.],[.03,.02,0.,.2],[0.,.04,0.,.6]])
    result=sample(path,np.linspace(0.,1.,1001))
    np.testing.assert_array_equal(result[0],path[0]);np.testing.assert_array_equal(result[-1],path[-1])
    assert (result>=path.min(0)-1e-12).all() and (result<=path.max(0)+1e-12).all()


def test_rigid_wrist_proposal_moves_hand_without_moving_wrist_center():
    from scipy.spatial.transform import Rotation
    from cluster.motion_pipeline.grasp_configuration_path import wrist_pose
    q=np.r_[[.1,.2,.8],[1.,0.,0.,0.],np.arange(43)*.01]
    origin=np.array([.5,-.2,1.]);offset=np.array([.01,-.02,.03]);rv=np.array([.2,-.1,.3])
    out=wrist_pose(q,origin,offset,rv)
    old_relative=origin-q[:3]
    reconstructed=out[:3]+Rotation.from_quat(out[[4,5,6,3]]).apply(old_relative)
    np.testing.assert_allclose(reconstructed,origin+offset,atol=1e-14)
    np.testing.assert_array_equal(out[7:],q[7:])


def test_rotation_and_finger_columns_follow_object_frame():
    from scipy.spatial.transform import Rotation
    from cluster.motion_pipeline.grasp_configuration_path import path_fingers,path_rotations
    values=np.zeros((3,13));values[1,3:6]=[.2,-.3,.1];values[:,6:]=np.arange(7)
    source=Rotation.from_euler('zyx',[.7,.2,-.1]).as_matrix()
    objects=Rotation.from_euler('z',np.array([.1,.6,.9])[:,None]).as_matrix();evidence={'finger_start_column':6}
    result=path_rotations(values,evidence,objects,source)
    expected=objects[1]@source.T@Rotation.from_rotvec(values[1,3:6]).as_matrix()@source@objects[1].T
    np.testing.assert_allclose(result[1],expected,atol=1e-14)
    np.testing.assert_allclose(result[[0,2]],np.broadcast_to(np.eye(3),(2,3,3)),atol=1e-14)
    np.testing.assert_array_equal(path_fingers(values,evidence),values[:,6:])


def test_contact_escape_routes_tangent_to_loaded_surface():
    from cluster.motion_pipeline.grasp_configuration_path import contact_escape
    # The direct route from the loaded circle boundary crosses its interior.
    # An escape must follow the curved boundary before a direct bridge clears.
    start=np.array([1.,.5]);goal=np.array([-.4,0.])
    clearance=lambda v:np.array([np.sum(v*v)-.16])
    valid=lambda v:bool((clearance(v)>=-1.e-9).all())
    path,evidence=contact_escape(start,goal,valid,clearance,[-.8,-.8],[1.2,1.2],[1.,1.])
    assert path is not None
    np.testing.assert_array_equal(path[0],start);np.testing.assert_array_equal(path[-1],goal)
    assert all(valid(v) for a,b in zip(path[:-1],path[1:]) for v in np.linspace(a,b,101))


def test_loaded_float32_archive_does_not_erase_small_optimization_steps():
    from cluster.motion_pipeline.grasp_configuration_path import wrist_pose
    q=np.r_[[.1,.2,.8],[1.,0.,0.,0.],np.zeros(43)].astype(np.float32)
    step=np.array([1.e-9,0.,0.]);out=wrist_pose(q,np.array([.5,0.,1.]),step,np.zeros(3))
    assert out.dtype==np.float64
    np.testing.assert_allclose(out[:3]-q[:3],step,rtol=1.e-5,atol=1.e-17)


def test_ordered_bridge_avoids_diagonal_corner_with_unchanged_checks():
    from cluster.motion_pipeline.grasp_configuration_path import ordered_bridge
    valid=lambda x:x[0]<.2 or x[1]>.8
    path,evidence=ordered_bridge(np.array([0.,0.]),np.array([1.,1.]),valid,np.ones(2),[[0],[1]])
    assert path is not None and len(path)==3
    np.testing.assert_array_equal(path[0],[0.,0.]);np.testing.assert_array_equal(path[-1],[1.,1.])
    assert all(valid(v) for a,b in zip(path[:-1],path[1:]) for v in np.linspace(a,b,501))
