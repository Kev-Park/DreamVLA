import numpy as np
from cluster.motion_pipeline.pickup_finger_feedback import bounded_clearance_step


def test_step_increases_linearized_clearance_and_respects_bounds():
    gradient=np.array([.025,-.015]);old=np.array([.01,-.02]);dt=.005
    new=bounded_clearance_step(old,gradient,.001,dt)
    assert gradient@(new-old)>0
    assert np.max(abs(new-old))<=.6*dt+1e-12
    np.testing.assert_allclose(bounded_clearance_step(np.array([.12,-.12]),gradient,.1,dt),[.12,-.12])


def test_safe_and_singular_contacts_leave_compensation_unchanged():
    old=np.array([.03,-.05])
    np.testing.assert_array_equal(bounded_clearance_step(old,[.02,.01],0.,.005),old)
    np.testing.assert_array_equal(bounded_clearance_step(old,[0.,0.],.001,.005),old)
