import numpy as np
from cluster.motion_pipeline.taper_contact_correction import envelope


def test_taper_preserves_prefix_and_avoids_incoming_interpolation_kick():
    clock=np.arange(451)/30
    weight=envelope(clock,7.633333333333333,.5)
    np.testing.assert_array_equal(weight[clock<=7.633333333333333],0.)
    np.testing.assert_array_equal(weight[clock>=8.133333333333333],1.)
    correction=.12*weight
    velocity=np.gradient(correction,clock)
    acceleration=np.gradient(velocity,clock)
    assert velocity.max()<.46
    assert abs(acceleration).max()<3.
    # The segment entering the onset frame must also remain unchanged.
    np.testing.assert_array_equal(correction[228:230],0.)
