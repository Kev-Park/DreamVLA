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


def test_motor_export_retains_measured_preload_not_physical_pose_as_command():
    from cluster.motion_pipeline.observed_acquisition_path import compose_motor
    physical=np.tile(np.linspace(-.8,-.2,14),(20,1));motor=physical+.15
    fitted=physical.copy();fitted[:,3]-=.02
    output,evidence=compose_motor(physical,motor,fitted,np.tile([[-1.,.0]],(14,1)))
    np.testing.assert_allclose(output,motor+(fitted-physical))
    np.testing.assert_allclose(output-fitted,.15)
    assert not evidence['added_velocity_feedforward']
