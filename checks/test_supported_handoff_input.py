import numpy as np
import pytest
from cluster.motion_pipeline.refinement_evidence import supported_handoff_input


def test_real_carry_and_handoff_allow_only_local_failed_release_synthesis():
    t=np.arange(601)/200;pose=np.zeros((601,7));pose[:,2]=np.minimum(t,.8);reference=pose.copy()
    support=t>1.5
    masks=dict(actual_support=support,unsupported_carry=(t>.2)&(t<1.5),required_hand_contact=t>.2,object_error_m=np.zeros(len(t)))
    audit=dict(complete=True,task_motion_screen_passed=False,metrics=dict(expected_supported_finish=True,maximum_object_lift_m=.8,reference_lift_m=.8,carry_contact_fraction=.99,carry_max_object_error_m=.02,carry_near_reference_fraction=1.,actual_unsupported_fraction_during_reference_carry=.86))
    evidence=supported_handoff_input(audit,t,pose,reference,masks)
    assert not evidence['qualification_inherited'] and not evidence['source_task_screen_passed']
    assert 1.5<evidence['safe_handoff_time_s']<1.7
    masks['actual_support']=np.zeros(len(t),bool)
    with pytest.raises(ValueError,match='handoff'):supported_handoff_input(audit,t,pose,reference,masks)
