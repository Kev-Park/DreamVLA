import hashlib,json
from types import SimpleNamespace
import mujoco
import numpy as np
from cluster.motion_pipeline.native_hand_bounds import physical_bounds,planning_bounds


def test_measured_physical_pose_can_exceed_soft_command_margin(tmp_path):
    m=mujoco.MjModel.from_xml_string('<mujoco><compiler angle="radian"/><worldbody><body><joint name="left_hand_index_0_joint" type="hinge" range="-1.57 0"/><geom type="sphere" size=".01" mass=".1"/></body></worldbody></mujoco>')
    names=['left_hand_index_0_joint']+[f'other{j}' for j in range(13)]
    file=tmp_path/'native.json';file.write_text(json.dumps(dict(complete=True,finger_target_limits_rad=dict(names=names,lower=[-1.49]*14,upper=[-.0785]*14))))
    model=SimpleNamespace(m=m,clip={'native_hand_target_limits':dict(path=str(file),sha256=hashlib.sha256(file.read_bytes()).hexdigest())})
    physical=physical_bounds(model,names[:1]);command=planning_bounds(model,names[:1])
    np.testing.assert_allclose(physical,[[-1.57,0.]])
    np.testing.assert_allclose(command,[[-1.49,-.0785]])
    observed=-.03048
    assert physical[0,0]<observed<physical[0,1]
    assert observed>command[0,1]
