"""Input eligibility for repairing a recorded carry, never motion acceptance."""


def contact_repair_first_frame(acquired_frame, unsafe_time_s, lead_s=.2):
    """Keep a measured clear prefix instead of reopening acquisition globally."""
    import math
    return int(acquired_frame) if unsafe_time_s is None else max(0,int(math.floor((unsafe_time_s-lead_s)*30+1e-9)))


def known_upper_body_fault_time(native_time,audit,*,fingers_only=False):
    times=[] if native_time is None else [float(native_time)]
    if not fingers_only:
        for row in audit.get('metrics',{}).get('unwanted_geometry_worst',[]):
            if row['depth_m']>.001 and any(any(k in body for k in ['shoulder','elbow','wrist','hand','torso','waist']) for body in row['bodies']):
                times.append(float(row['time_s']))
    return min(times) if times else None


def identical_reference_prefix(candidate,source,anchor):
    """A new suffix cannot license reinterpreting any measured prefix input."""
    import numpy as np
    np.testing.assert_array_equal(candidate['time'],source['time'])
    take=source['time']<=anchor+1e-9
    assert take.any() and abs(source['time'][np.flatnonzero(take)[-1]]-anchor)<1e-7
    for key in ['root_pose_wxyz','body_joint_positions','finger_joint_positions','finger_physical_joint_positions','object_pose_wxyz']:
        np.testing.assert_array_equal(candidate[key][take],source[key][take])
    for key in ['body_joint_names','finger_joint_names']:np.testing.assert_array_equal(candidate[key],source[key])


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


def supported_handoff_input(audit,time,pose,reference,masks):
    """A measured carry and real handoff can seed a failed-release repair only."""
    import numpy as np
    m=audit['metrics'];assert audit['complete'] and m['expected_supported_finish']
    checks=dict(full_lift=m['maximum_object_lift_m']>=.8*m['reference_lift_m'],
        required_hand_contact=m['carry_contact_fraction']>=.95,
        bounded_carry=m['carry_max_object_error_m']<.05,
        near_reference=m['carry_near_reference_fraction']>=.95)
    if not all(checks.values()):raise ValueError('No observed carry for release synthesis: '+str(checks))
    dt=float(np.median(np.diff(time)));width=max(1,int(round(.1/dt)))
    near=np.linalg.norm(pose[:,:2]-reference[-1,:2],axis=1)<.05
    elevated=pose[:,2]-pose[0,2]>.5*(reference[:,2].max()-reference[0,2])
    good=masks['actual_support']&near&elevated&(masks['object_error_m']<.05)
    runs=np.flatnonzero(np.convolve(good.astype(int),np.ones(width,dtype=int),'valid')==width)
    if not len(runs):raise ValueError('No sustained native supported handoff near the target')
    handoff=int(runs[0]+width-1)
    free=masks['unsupported_carry']&~masks['actual_support']&masks['required_hand_contact']&(masks['object_error_m']<.05)
    free[handoff:]=False;carry_width=max(1,int(round(.5/dt)))
    if not np.any(np.convolve(free.astype(int),np.ones(carry_width,dtype=int),'valid')==carry_width):
        raise ValueError('No sustained unsupported hand carry before placement')
    return dict(source_task_screen_passed=bool(audit['task_motion_screen_passed']),
        safe_handoff_time_s=float(time[handoff]),observed_unsupported_fraction=m['actual_unsupported_fraction_during_reference_carry'],
        checks=checks,qualification_inherited=False,qualification_thresholds_changed=False,
        scope='Input for local synthesis only: a real carry and supported handoff were observed, but the source release may fail. Exclude its failed future from the geometry-error scenario. Fresh full-task native qualification remains mandatory.')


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
