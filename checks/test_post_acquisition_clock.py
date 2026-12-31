import numpy as np
from cluster.motion_pipeline.retime_after_acquisition import transport_clock,resample


def test_transport_retiming_preserves_acquisition_and_source_semantics():
    time=np.arange(451)/30;anchor=8.
    clock,source=transport_clock(time,anchor,.5)
    assert (np.diff(source)>=0).all() and source[-1]==time[-1]
    np.testing.assert_array_equal(source[:241],time[:241])
    assert abs((source[242]-source[241])*30-1)<.02
    assert abs((source[301]-source[300])*30-.5)<1e-10
    pose=np.c_[time,np.zeros((len(time),2)),np.ones(len(time)),np.zeros((len(time),3))]
    data=dict(time=time,root_pose_wxyz=pose,finger_joint_positions=np.sin(time[:,None])*np.ones((1,14)),source_video_time_s=time*.8)
    out=resample(data,clock,source,anchor)
    for key in data:np.testing.assert_array_equal(out[key][:241],data[key][:241])
    np.testing.assert_allclose(out['root_pose_wxyz'][:,0],source)
    np.testing.assert_allclose(out['source_video_time_s'],source*.8)
