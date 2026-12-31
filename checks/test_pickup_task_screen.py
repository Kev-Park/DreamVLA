import numpy as np
from cluster.motion_pipeline.pickup_task_screen import task_metrics


def example():
    t=np.arange(151)/30;pose=np.zeros((len(t),7));pose[:,3]=1.;pose[:,2]=np.minimum(.2,t*.2)
    supported=(t<=.05)|(t>=3.);carry=(pose[:,2]>.01)&~supported
    force=np.zeros((len(t),2,3));force[carry,:,2]=5.
    environment=np.zeros((len(t),3));environment[supported,2]=9.81
    data=dict(time=t,reference_object=pose,object_pose_wxyz=pose.copy(),object_hand_force=force,object_environment_contact_force=environment)
    clip=dict(mass_kg=1.,active_hands=['left','right'],last_timestamp_s=4.)
    return data,clip,supported


def test_supported_release_is_not_missing_carry_contact():
    data,clip,supported=example()
    metrics,passed=task_metrics(data,clip,['left_hand_middle','right_hand_middle'],supported)
    assert passed and metrics['carry_contact_fraction']==1.
    legacy=(data['reference_object'][:,2]>.05)
    assert (np.linalg.norm(data['object_hand_force'][legacy],axis=-1).sum(1)>.1).mean()<.8


def test_resting_on_support_during_expected_carry_fails():
    data,clip,supported=example();data['object_environment_contact_force'][:,2]=9.81
    metrics,passed=task_metrics(data,clip,['left_hand_middle','right_hand_middle'],supported)
    assert not passed and metrics['actual_unsupported_fraction_during_reference_carry']==0.
