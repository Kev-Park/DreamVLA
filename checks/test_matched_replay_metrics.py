import numpy as np
from cluster.motion_pipeline.matched_replay_metrics import prefix_comparison


def fixture():
    obj=np.zeros((5,7));obj[:,3]=1.
    return dict(time=np.arange(5)*.1,qpos=np.zeros((5,50)),object_pose_wxyz=obj,finger_controller_reference=np.zeros((5,14)))


def test_prefix_excludes_commanded_changes_but_reports_prior_divergence():
    base=fixture();candidate=fixture();candidate['finger_controller_reference'][3:,0]=.1
    candidate['object_pose_wxyz'][3:,0]=.5
    result=prefix_comparison(base,candidate)
    assert result['prefix_samples']==3 and result['maximum_prefix_object_position_difference_m']==0. and result['physical_prefix_comparable']
    candidate['object_pose_wxyz'][1,0]=.002
    result=prefix_comparison(base,candidate)
    assert result['maximum_prefix_object_position_difference_m']==.002 and not result['physical_prefix_comparable']


def test_repeated_control_compares_the_entire_trace():
    result=prefix_comparison(fixture(),fixture())
    assert result['first_changed_command_time_s'] is None and result['prefix_samples']==5 and result['physical_prefix_comparable']
