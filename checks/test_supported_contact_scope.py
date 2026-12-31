from types import SimpleNamespace
from cluster.motion_pipeline.supported_carry_clearance import SupportedCarryProblem


def test_hard_grasp_scope_leaves_approach_and_withdrawal_as_pose_priors():
    problem=SimpleNamespace(grasp_constraint_interval=(167.,420.))
    active=lambda i,u=0.:SupportedCarryProblem.requires_grasp_frame(problem,i,u)
    assert not active(0)
    assert not active(166,.75)
    assert active(167)
    assert active(300,.5)
    assert active(419,.75)
    assert not active(420)
    assert not active(542)
