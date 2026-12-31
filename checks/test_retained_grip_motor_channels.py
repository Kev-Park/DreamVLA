import numpy as np
from cluster.motion_pipeline.retain_acquired_grasp import held_finger_channels,source_release_relation,blend_grasp_relation
from scipy.spatial.transform import Rotation


def test_observed_grasp_correction_preserves_anchor_and_rigid_end_relation():
    first=dict(position_object=[.1,0,0],rotation_object=np.eye(3))
    observed=dict(position_object=[.09,.01,0],rotation_object=Rotation.from_euler('z',.1).as_matrix())
    start=blend_grasp_relation(first,observed,0.)
    end=blend_grasp_relation(first,observed,1.)
    np.testing.assert_array_equal(start['position_object'],first['position_object'])
    np.testing.assert_allclose(start['rotation_object'],first['rotation_object'],atol=1e-12)
    np.testing.assert_allclose(end['position_object'],observed['position_object'],atol=1e-12)
    np.testing.assert_allclose(end['rotation_object'],observed['rotation_object'],atol=1e-12)
    clock=np.arange(121)/30;physical=np.zeros((121,14));motor=np.ones_like(physical)
    desired,commands,duration=held_finger_channels(clock,physical,motor,np.full(14,.1),np.arange(14),30,90,110,.8)
    assert duration>=.8
    np.testing.assert_array_equal(desired[:31],physical[:31])
    np.testing.assert_array_equal(commands[:31],motor[:31])
    np.testing.assert_allclose(desired[60],.1)
    np.testing.assert_array_equal(commands[60],motor[30])


def test_grip_transport_does_not_flatten_timed_loaded_motor_relief():
    clock=np.arange(121)/30;physical=np.full((121,14),.2)
    motor=np.tile(np.linspace(.8,.3,121)[:,None],(1,14))
    desired,commands,_=held_finger_channels(clock,physical,motor,np.full(14,.25),np.arange(14),30,90,110)
    np.testing.assert_array_equal(commands,motor)
    np.testing.assert_allclose(desired[60],.25)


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
