import numpy as np
from cluster.motion_pipeline.retime_complete_pickup import preserve_nominal_drive_load


def test_retiming_preserves_nominal_pd_load_torque():
    t=np.arange(20)/30;v=np.linspace(-.1,.1,14);gain=np.full(14,1.25/15)
    physical=t[:,None]*v;load=np.linspace(-.03,.03,14)
    old=dict(time=t,finger_physical_joint_positions=physical,finger_joint_positions=physical+load+gain*v)
    source=np.arange(39)/60
    arrays=dict(finger_joint_positions=source[:,None]*v+load+gain*v)
    motor,ff=preserve_nominal_drive_load(arrays,old,source,.5,gain)
    new_torque=15*(motor-source[:,None]*v)-1.25*.5*v
    np.testing.assert_allclose(new_torque,np.tile(15*load,(len(source),1)),atol=1e-12)
    np.testing.assert_allclose(ff,np.tile(.5*gain*v,(len(source),1)),atol=1e-12)


def test_stationary_target_unchanged_even_with_stale_auxiliary_feedforward():
    t=np.arange(20)/30;physical=np.tile(np.linspace(-.4,.4,14),(20,1));motor=physical+.1
    old=dict(time=t,finger_physical_joint_positions=physical,finger_joint_positions=motor,finger_velocity_feedforward_rad=np.ones_like(motor))
    changed,ff=preserve_nominal_drive_load(dict(finger_joint_positions=motor),old,t,.5,np.full(14,1/12))
    np.testing.assert_allclose(changed,motor,atol=1e-14);np.testing.assert_allclose(ff,0,atol=1e-14)
