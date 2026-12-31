import numpy as np
from cluster.motion_pipeline.prepare_native_contact_command_bank import bounded_local_load


def test_load_refinement_reaches_unsaturated_target_without_touching_other_drives():
    base=np.full((7,14),-1.2);target=np.full_like(base,-.25)
    weight=np.r_[np.zeros(3),np.linspace(.1,1,4)]
    low=np.full(14,-1.);high=np.ones(14)
    out=bounded_local_load(base,[3],target,weight,low,high)
    np.testing.assert_array_equal(out[:3],base[:3])
    np.testing.assert_array_equal(out[:,:3],base[:,:3]);np.testing.assert_array_equal(out[:,4:],base[:,4:])
    assert out[-1,3]==-.25
    assert out[3,3]>-1.
