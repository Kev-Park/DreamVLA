"""Input eligibility for repairing a recorded carry, never motion acceptance."""


def contact_repair_first_frame(acquired_frame, unsafe_time_s, lead_s=.2):
    """Keep a measured clear prefix instead of reopening acquisition globally."""
    import math
    return int(acquired_frame) if unsafe_time_s is None else max(0,int(math.floor((unsafe_time_s-lead_s)*30+1e-9)))


def validate_carry_motor_composition(body,recipe,parent,anchor):
    """Independent body/motor branches must share exact source commands/clock."""
    import numpy as np
    for key in ['time','object_pose_wxyz','body_joint_names','finger_joint_names','source_video_time_s']:
        np.testing.assert_array_equal(body[key],parent[key]);np.testing.assert_array_equal(recipe[key],parent[key])
    np.testing.assert_array_equal(body['finger_joint_positions'],parent['finger_joint_positions'])
    for key in ['root_pose_wxyz','body_joint_positions']:np.testing.assert_array_equal(recipe[key],parent[key])
    prefix=parent['time']<=anchor+1e-9
    for key in ['root_pose_wxyz','body_joint_positions','finger_joint_positions']:
        np.testing.assert_array_equal(body[key][prefix],parent[key][prefix])
        np.testing.assert_array_equal(recipe[key][prefix],parent[key][prefix])


def original_zero_control_motor_history(reference,profile):
    """Retain original interpolation/clamping order, not resampled clipped drives."""
    import numpy as np
    np.testing.assert_array_equal(profile['parameters'],np.zeros(8))
    assert profile.get('playback_rate',1.)==1. and not profile.get('finger_reference_variants')
    assert not any(profile.get(k,0.) for k in ['velocity_lead_s','finger_reference_advance_frames','diagnostic_preload_scale','diagnostic_body_feedback_gain','diagnostic_collision_projection_margin_m'])
    return np.asarray(reference).copy()


def carry_input(audit):
    if not audit.get('complete'):raise ValueError('Incomplete native audit')
    if audit.get('task_motion_screen_passed'):
        return dict(source_task_screen_passed=True,qualification_inherited=False)
    m=audit['metrics']
    checks=dict(full_reference_height=m['maximum_object_lift_m']>=.8*m['reference_lift_m'],
        sustained_required_hand_contact=m['carry_contact_fraction']>=.95,
        sustained_unsupported_carry=m['actual_unsupported_fraction_during_reference_carry']>=.95,
        bounded_carry_track=m['carry_max_object_error_m']<=.05,
        supported_finish=m['actual_supported_finish_fraction']>=.95,
        stable_finish=bool(m['endpoint_stable']),bounded_finish=m['final_position_error_m']<=.08)
    if not all(checks.values()):raise ValueError('No bounded complete-carry evidence for refinement: '+str(checks))
    return dict(source_task_screen_passed=False,source_is_near_miss=True,checks=checks,
        qualification_inherited=False,qualification_thresholds_changed=False,
        scope='Observed nearby unsupported transport and stable support transfer permit a local error scenario only. Original task, mechanical and visual promotion gates remain mandatory. No object reference is changed.')
