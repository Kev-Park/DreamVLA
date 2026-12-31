from cluster.motion_pipeline.refinement_evidence import contact_repair_first_frame,known_upper_body_fault_time


def test_late_unsafe_contact_does_not_reopen_successful_acquisition():
    assert contact_repair_first_frame(230,10.72)==315
    assert contact_repair_first_frame(230,7.1)==207
    assert contact_repair_first_frame(230,None)==230


def test_arm_repair_includes_earlier_real_body_contact_without_reopening_finger_only_scope():
    audit=dict(metrics=dict(unwanted_geometry_worst=[dict(time_s=8.7,depth_m=.0024,bodies=['torso_link','right_shoulder_yaw_link'])]))
    assert known_upper_body_fault_time(11.8,audit)==8.7
    assert known_upper_body_fault_time(11.8,audit,fingers_only=True)==11.8
    assert contact_repair_first_frame(230,known_upper_body_fault_time(11.8,audit))==255
