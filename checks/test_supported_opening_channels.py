import numpy as np
from cluster.motion_pipeline.normalize_supported_opening import opening_channels,closure_channels


def test_closure_uses_existing_dwell_and_preserves_loaded_motor_schedule():
    t=np.arange(181)/30;physical=np.zeros((181,14));motor=physical.copy()
    u=np.clip((t-1)/2,0.,1.);physical[:,0]=.4*u;physical[:,1]=.4*u*u
    motor=physical.copy();motor[:,0]+=.5*u;motor[:,1]+=.3*u
    desired,commands,ff,proof=closure_channels(t,physical,motor,np.array([0,1]),30,90,np.full(14,1.25/15))
    np.testing.assert_array_equal(commands[:31],motor[:31])
    np.testing.assert_array_equal(commands[90:],motor[90:])
    np.testing.assert_array_equal(commands[:,7:],motor[:,7:])
    assert 0.<desired[60,0]<physical[60,0]
    np.testing.assert_allclose(desired[:,1],desired[:,0]**2/.4,atol=.00004)
    assert proof['minimum_source_clock_rate']>0 and proof['path_order_preserved']


def test_reversed_closed_dwell_is_replaced_by_bounded_opening_without_changing_transport():
    t=np.arange(151)/30;physical=np.full((151,14),.8);motor=np.full_like(physical,1.)
    physical[90:]=.1;motor[90:]=.1
    desired,commands,compensation,proof=opening_channels(t,physical,motor,np.array([0,1]),30,90,np.full(14,1.25/15))
    np.testing.assert_array_equal(desired[:31],physical[:31]);np.testing.assert_array_equal(commands[:31],motor[:31])
    np.testing.assert_array_equal(desired[90:],physical[90:]);np.testing.assert_array_equal(commands[90:],motor[90:])
    np.testing.assert_array_equal(desired[:,2:],physical[:,2:]);np.testing.assert_array_equal(commands[:,2:],motor[:,2:])
    assert desired[60,0]<.5 and commands[60,0]<.5
    assert desired[60,0]==physical[90,0] and proof['opening_complete_frame']<90
    assert proof['maximum_physical_opening_speed_rad_s']<=2.6
    assert abs(compensation[36,0])>0 and compensation[30,0]==0
    assert compensation[60,0]==0 and abs(compensation[90,0])<1e-12
