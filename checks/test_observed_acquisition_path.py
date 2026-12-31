import numpy as np
from cluster.motion_pipeline.observed_acquisition_path import interpolate


def test_observed_path_preserves_endpoints_and_stops_smoothly():
    t=np.linspace(0.,1.,21);values=np.c_[np.sin(t),t*t,-t]
    edge=interpolate(t,values,np.array([0.,1.]))
    np.testing.assert_allclose(edge,values[[0,-1]],atol=1e-14)
    h=1e-5;sample=interpolate(t,values,np.array([0.,h,2*h,1-2*h,1-h,1.]))
    np.testing.assert_allclose((sample[1]-sample[0])/h,0.,atol=1e-5)
    np.testing.assert_allclose((sample[-1]-sample[-2])/h,0.,atol=1e-5)
    np.testing.assert_allclose((sample[2]-2*sample[1]+sample[0])/h**2,0.,atol=.1)
    assert np.isfinite(interpolate(t,values,np.linspace(-1.,2.,500))).all()
