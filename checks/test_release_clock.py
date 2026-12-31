import numpy as np
from cluster.motion_pipeline.prepare_release_latency_bank import release_clock


def test_release_warp_preserves_path_order_and_both_fixed_ends():
    t=np.arange(601)/30
    for lead in [0.,.025,.05,.075,.1,.125,.15,.2]:
        clock,begin=release_clock(t,12.,14.,lead)
        assert (np.diff(clock)>0).all()
        np.testing.assert_array_equal(clock[t<=begin],t[t<=begin])
        np.testing.assert_array_equal(clock[t>=14.5],t[t>=14.5])
        assert abs(clock[np.argmin(abs(t-12.))]-(12.+lead))<1e-12
