import numpy as np
import pytest
from cluster.motion_pipeline.refinement_evidence import original_zero_control_motor_history


def test_prefix_keeps_unclipped_reference_not_a_resampled_clamp():
    original=np.tile(np.array([-2.,-.5,.5,2.])[:,None],(1,14))
    result=original_zero_control_motor_history(original,dict(parameters=[0.]*8,playback_rate=1.))
    np.testing.assert_array_equal(result,original)
    result[0,0]=9.;assert original[0,0]==-2.
    with pytest.raises(AssertionError):original_zero_control_motor_history(original,dict(parameters=[.1]*8))
    with pytest.raises(AssertionError):original_zero_control_motor_history(original,dict(parameters=[0.]*8,velocity_lead_s=.1))
