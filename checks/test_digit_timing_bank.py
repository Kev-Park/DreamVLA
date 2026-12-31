import numpy as np
from cluster.motion_pipeline.prepare_digit_timing_bank import digit_clock


def test_digit_timing_retains_order_and_exact_unchanged_boundaries():
    t=np.arange(1801)/200;center=5.915
    for width in [1.,1.5,2.]:
        for offset in [-4/30,4/30]:
            clock=digit_clock(t,center,width,offset)
            assert np.diff(clock).min()>0
            outside=(t<=center-width)|(t>=center+width)
            np.testing.assert_array_equal(clock[outside],t[outside])
            assert abs(np.interp(center,t,clock)-center-offset)<1e-12


def test_zero_offset_is_exact_baseline():
    t=np.arange(271)/30
    np.testing.assert_array_equal(digit_clock(t,5.915,2.,0.),t)
