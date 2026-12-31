import numpy as np
from cluster.motion_pipeline.prepare_native_contact_command_bank import bounded_local_offset


def test_local_offset_does_not_reclamp_unmodified_feedforward_prefix():
    base=np.full((9,14),-1.2);base[:,7:]=1.2
    weight=np.r_[np.zeros(4),np.linspace(.1,1,5)]
    lower=np.full(14,-1.);upper=np.ones(14)
    out=bounded_local_offset(base,[2],[1.],.03,weight,lower,upper)
    np.testing.assert_array_equal(out[:4],base[:4])
    np.testing.assert_array_equal(out[:,3:],base[:,3:])
    assert (out[4:,2]<=1.).all()
    assert (out[4:,2]>-1.).all(), 'Opening must affect a saturated drive smoothly'
    np.testing.assert_array_equal(bounded_local_offset(base,[2],[1.],0.,weight,lower,upper),base)
