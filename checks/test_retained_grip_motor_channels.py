import numpy as np
from cluster.motion_pipeline.retain_acquired_grasp import held_finger_channels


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
