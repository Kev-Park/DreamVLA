import numpy as np
from cluster.motion_pipeline.retime_supported_acquisition import warped_clock


def test_dwell_preserves_monotone_source_and_supported_anchor():
    old=np.arange(301)/30;clock,source=warped_clock(old,3.6,2.5)
    assert (np.diff(source)>=-1e-12).all()
    np.testing.assert_allclose(source[[0,-1]],old[[0,-1]],atol=1e-12)
    plateau=(clock>=3.8)&(clock<=6.3)
    np.testing.assert_allclose(source[plateau],3.6)
    np.testing.assert_allclose(np.diff(clock),1/30,atol=1e-12)
    # Slow before/after the dwell instead of adding a discontinuous clock jump.
    speed=np.gradient(source,clock)
    assert speed.min()>-1e-10 and speed.max()<1.00001
