import copy
import numpy as np
import pytest
from cluster.motion_pipeline.refinement_evidence import validate_carry_motor_composition


def test_only_independent_exact_parent_body_and_motor_branches_can_compose():
    t=np.arange(61)/30
    parent=dict(time=t,object_pose_wxyz=np.zeros((61,7)),root_pose_wxyz=np.zeros((61,7)),body_joint_positions=np.zeros((61,29)),finger_joint_positions=np.ones((61,14)),body_joint_names=np.arange(29),finger_joint_names=np.arange(14),source_video_time_s=t)
    body=copy.deepcopy(parent);recipe=copy.deepcopy(parent)
    body['root_pose_wxyz'][31:,0]=.02;recipe['finger_joint_positions'][40:,0]=.9
    validate_carry_motor_composition(body,recipe,parent,1.)
    recipe['body_joint_positions'][50,0]=.1
    with pytest.raises(AssertionError):validate_carry_motor_composition(body,recipe,parent,1.)
    recipe['body_joint_positions'][50,0]=0
    recipe['finger_joint_positions'][20,0]=.9
    with pytest.raises(AssertionError):validate_carry_motor_composition(body,recipe,parent,1.)
