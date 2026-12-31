import copy
import numpy as np
import pytest
from cluster.motion_pipeline.refinement_evidence import identical_reference_prefix


def test_changed_suffix_never_hides_changed_native_acquisition_inputs():
    t=np.arange(61)/30
    source=dict(time=t,root_pose_wxyz=np.zeros((61,7)),body_joint_positions=np.zeros((61,29)),finger_joint_positions=np.zeros((61,14)),finger_physical_joint_positions=np.zeros((61,14)),object_pose_wxyz=np.zeros((61,7)),body_joint_names=np.arange(29),finger_joint_names=np.arange(14))
    candidate=copy.deepcopy(source);candidate['body_joint_positions'][40:,0]=.1
    identical_reference_prefix(candidate,source,1.)
    candidate['finger_joint_positions'][20,0]=.01
    with pytest.raises(AssertionError):identical_reference_prefix(candidate,source,1.)
