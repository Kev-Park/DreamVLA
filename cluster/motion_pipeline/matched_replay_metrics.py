"""Describe replay differences before any commanded intervention."""
import numpy as np


def prefix_comparison(baseline,candidate):
    np.testing.assert_array_equal(baseline['time'],candidate['time'])
    time=candidate['time']
    delta=abs(candidate['finger_controller_reference']-baseline['finger_controller_reference'])
    changed=np.flatnonzero((delta>3e-6).any(1))
    first=int(changed[0]) if len(changed) else len(time)
    if not first:return dict(first_changed_command_time_s=float(time[0]),prefix_samples=0,physical_prefix_comparable=False)
    qdiff=abs(candidate['qpos'][:first]-baseline['qpos'][:first])
    position=np.linalg.norm(candidate['object_pose_wxyz'][:first,:3]-baseline['object_pose_wxyz'][:first,:3],axis=1)
    a=np.asarray(candidate['object_pose_wxyz'][:first,3:],dtype=np.float64)
    b=np.asarray(baseline['object_pose_wxyz'][:first,3:],dtype=np.float64)
    norm=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1);assert (norm>1e-12).all()
    quaternion=np.abs((a*b).sum(1)/norm)
    angle=2*np.arccos(np.clip(quaternion,0.,1.))
    return dict(first_changed_command_time_s=float(time[first]) if len(changed) else None,prefix_samples=first,
                maximum_prefix_body_joint_difference_rad=float(qdiff[:,7:36].max()),maximum_prefix_finger_difference_rad=float(qdiff[:,36:].max()),
                maximum_prefix_root_position_difference_m=float(qdiff[:,:3].max()),maximum_prefix_object_position_difference_m=float(position.max()),
                maximum_prefix_object_angle_difference_rad=float(angle.max()),
                physical_prefix_comparable=bool(position.max()<.001 and qdiff[:,7:].max()<.01),
                comparability_thresholds_are_diagnostic_not_pickup_gates=True)
