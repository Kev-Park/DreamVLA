import numpy as np
from cluster.motion_pipeline.retain_acquired_grasp import held_finger_channels,source_release_relation


def test_loaded_physical_measurement_does_not_replace_compensated_motor_target():
    clock=np.arange(121)/30
    physical=np.zeros((121,14));motor=np.ones_like(physical)*.8
    motor[:,7:]=-.6
    measured=np.ones(14)*.2;active=np.arange(7)
    desired,commands,duration=held_finger_channels(clock,physical,motor,measured,active,30,90,110)
    np.testing.assert_array_equal(commands[:31],motor[:31])
    np.testing.assert_array_equal(desired[:31],physical[:31])
    np.testing.assert_array_equal(commands[60,:7],motor[30,:7])
    np.testing.assert_allclose(desired[60,:7],measured[:7])
    assert abs(commands[60,0]-desired[60,0])>.5
    np.testing.assert_array_equal(commands[:,7:],motor[:,7:])
    np.testing.assert_array_equal(desired[:,7:],physical[:,7:])
    np.testing.assert_array_equal(commands[110:],motor[110:])


def test_source_opening_waveform_is_not_blended_a_second_time():
    clock=np.arange(121)/30
    physical=np.full((121,14),.2);motor=np.full((121,14),.8)
    u=np.linspace(0,1,21);u=u**3*(10+u*(-15+6*u))
    physical[90:111]=.2*(1-u[:,None]);motor[90:111]=.8*(1-u[:,None])
    physical[111:]=0.;motor[111:]=0.
    desired,commands,_=held_finger_channels(clock,physical,motor,np.full(14,.2),np.arange(14),30,90,110)
    np.testing.assert_allclose(desired[90:],physical[90:],atol=1e-12)
    np.testing.assert_allclose(commands[90:],motor[90:],atol=1e-12)
    for progress in [0.,.25,.5,.75,1.]:
        pos=np.array([progress*.1,0.,0.]);B=np.eye(3)
        p,C=source_release_relation(pos,B,np.zeros(3),B,dict(position_object=[0,0,0],rotation_object=B),progress)
        np.testing.assert_array_equal(p,pos);np.testing.assert_allclose(C,B)
