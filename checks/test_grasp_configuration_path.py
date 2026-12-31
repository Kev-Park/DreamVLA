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
