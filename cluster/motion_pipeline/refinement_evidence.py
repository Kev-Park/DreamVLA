"""Input eligibility for repairing a recorded carry, never motion acceptance."""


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
