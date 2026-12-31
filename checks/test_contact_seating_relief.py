import numpy as np
from cluster.motion_pipeline.contact_seating_relief import propose


def test_transient_relief_preserves_other_controls_and_endpoint():
    t=np.arange(301)/200
    reference=np.tile(np.linspace(0.,-.8,len(t))[:,None],(1,14))
    initial=reference[0].copy()
    values,evidence=propose(t,reference,1.05,5,initial)
    np.testing.assert_array_equal(values[0],reference)
    np.testing.assert_array_equal(values[:,:,[j for j in range(14) if j!=5]],np.tile(reference[:,[j for j in range(14) if j!=5]],(8,1,1)))
    np.testing.assert_array_equal(values[:,-1],np.tile(reference[-1],(8,1)))
    outside=(t<=evidence['support_seconds'][0])|(t>=evidence['support_seconds'][1])
    np.testing.assert_array_equal(values[:,outside],np.tile(reference[outside],(8,1,1)))
    assert (values[:,:,5]>=reference[None,:,5]).all()
    assert (values[:,:,5]<=0.).all()
