"""Contact-aware reconstruction ranking must retain complete safe carries."""
from cluster.motion_pipeline.pickup_control_search import cost,proposals


def test_complete_safe_carry_beats_intersecting_carry_and_dropped_object():
    base=dict(mean_error_during_lift_m=.01,final_object_error_m=.02,
              maximum_object_lift_m=.7,reference_lift_m=.7,
              close_to_reference_during_lift_fraction=1.,
              both_required_hands_contact_fraction_during_lift=1.)
    clear=dict(base,maximum_native_hand_object_penetration_m=.002,
               maximum_native_nonhand_object_penetration_m=.0005)
    deep=dict(base,maximum_native_hand_object_penetration_m=.012,
              maximum_native_nonhand_object_penetration_m=.0005)
    dropped=dict(clear,mean_error_during_lift_m=.65,final_object_error_m=.7,
                 maximum_object_lift_m=.01,close_to_reference_during_lift_fraction=0.,
                 both_required_hands_contact_fraction_during_lift=0.)
    assert cost(clear)<cost(deep)<cost(dropped)
    assert cost(clear)==cost(base)
    assert cost(dict(clear,maximum_native_nonhand_object_penetration_m=.004))>cost(clear)


def test_incumbent_retains_separate_loaded_closure_timing():
    profile=dict(parameters=[0.,.005,0.,0.,0.,0.,0.,0.],ramp=True,
                 time_offset_s=0.,ramp_duration_s=.3,velocity_lead_s=0.,
                 closure_time_offset_s=2.428333333333333,closure_ramp_duration_s=.35)
    case=dict(clip='clip06',profile=profile,mean_error_during_lift_m=.008,
              final_object_error_m=.039,maximum_object_lift_m=.716,
              reference_lift_m=.717,close_to_reference_during_lift_fraction=1.,
              both_required_hands_contact_fraction_during_lift=.996)
    manifest=dict(clips=[dict(clip='clip06',active_hands=['left','right'],last_timestamp_s=10.)])
    result=proposals([case],manifest,1,8,301230)
    assert result[0]['per_clip']['clip06']==profile['parameters']
    assert result[0]['per_clip_timing']['clip06']=={k:v for k,v in profile.items() if k!='parameters'}
    assert all(abs(v['per_clip_timing']['clip06']['closure_time_offset_s']-2.428333333333333)<.5 for v in result)


def test_unqualified_grip_gains_follow_checksums_without_inheriting_approval(tmp_path):
    import json
    import pytest
    pytest.importorskip('mujoco')
    from cluster.motion_pipeline.reference_diagnostics import digest
    from cluster.motion_pipeline.retime_contact_settling import gain_report
    state=tmp_path/'clip05.npz';state.write_bytes(b'geometry hypothesis')
    native=tmp_path/'native.json';native.write_text(json.dumps(dict(complete=True)))
    packet=state.with_suffix('.json')
    packet.write_text(json.dumps(dict(schema='geometric_grip_initialization_v1',qualified=False,
        state_sha256=digest(state),source_native_report=str(native),source_native_report_sha256=digest(native))))
    plan=dict(grip_source_kind='unqualified_geometric_initialization',grip_initialization_sha256=digest(packet))
    assert gain_report(state,plan)==native
    native.write_text(json.dumps(dict(complete=True,changed=True)))
    with pytest.raises(AssertionError):gain_report(state,plan)
