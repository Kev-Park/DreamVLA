from cluster.motion_pipeline.refinement_evidence import contact_repair_first_frame


def test_late_unsafe_contact_does_not_reopen_successful_acquisition():
    assert contact_repair_first_frame(230,10.72)==315
    assert contact_repair_first_frame(230,7.1)==207
    assert contact_repair_first_frame(230,None)==230
