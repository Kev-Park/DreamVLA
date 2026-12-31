import numpy as np
import pytest
from cluster.motion_pipeline.grip_initialization import motor_export_physical_source


def test_fresh_supported_target_replaces_historical_motor_without_double_baking():
    data=dict(finger_joint_positions=np.full((4,14),1.2),finger_physical_joint_positions=np.full((4,14),.2))
    clip=dict(supported_grasp_fit=dict(current_grasp_targets_sha256='new_targets'))
    physical,proof=motor_export_physical_source(data,clip,'new_targets')
    np.testing.assert_array_equal(physical,data['finger_physical_joint_positions'])
    np.testing.assert_array_equal(data['finger_joint_positions'],np.full((4,14),1.2))
    assert proof['historical_motor_not_added_to_new_proposal']
    with pytest.raises(AssertionError):motor_export_physical_source(data,clip,'stale_targets')
    clip['finger_motor_reference']={'already_exported':True}
    with pytest.raises(AssertionError):motor_export_physical_source(data,clip,'new_targets')
