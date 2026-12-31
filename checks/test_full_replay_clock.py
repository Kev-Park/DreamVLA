import numpy as np
from cluster.motion_pipeline.review_clock import clocks


def test_native_terminal_hold_is_visible_beyond_reference_end():
    time=np.arange(3438)*.005
    display,reference,state=clocks(time,1.,15.133333333333333)
    assert state[-1]>17.15 and time[-1]-state[-1]<1/30
    assert reference.max()<=15.133333333333333
    assert (reference[display>15.133333333333333]==15.133333333333333).all()


def test_slow_replay_and_frozen_fixture_keep_their_original_clocks():
    time=np.arange(201)*.005
    display,reference,state=clocks(time,.5,.4)
    assert abs(state[-1]-1.)<1e-12 and reference[-1]==.4
    display,reference,state=clocks(time,1.,10.,freeze=6.28)
    np.testing.assert_allclose(reference,6.28)
    np.testing.assert_allclose(display,state)
