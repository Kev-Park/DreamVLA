from types import SimpleNamespace
import numpy as np
from cluster.motion_pipeline.cartesian_body_clearance import add_interpolated_wrist_intervals


def problem(editable):
    return SimpleNamespace(preserve_first=0,preserve_until=1,
        model=SimpleNamespace(clip={'active_hands':['right']}),m=SimpleNamespace(body=lambda n:SimpleNamespace(id=0)),
        d=SimpleNamespace(xpos=np.array([[.0005,0.,0.]]),xmat=np.eye(3).reshape(1,9)),dense_pose=lambda *args:None,
        interpolated_grasp_target=lambda *args:(np.zeros(3),np.eye(3)),time_editable=lambda *args:editable,
        actionable_bad={},actionable_depth=0.,critical_locations=set())


def test_wrist_error_selects_a_window_without_any_collision():
    p=problem(True);bad,worst=add_interpolated_wrist_intervals(p,np.zeros((2,50)),{},0.)
    assert bad[0]>.00039 and p.actionable_depth>.00039 and worst==0.
    assert p.critical_locations=={(0,.25),(0,.5),(0,.75)}


def test_immutable_prefix_is_measured_but_not_scheduled():
    p=problem(False);bad,worst=add_interpolated_wrist_intervals(p,np.zeros((2,50)),{},0.)
    assert not bad and not p.actionable_bad and not p.critical_locations
    assert p.interpolated_grasp_tracking['maximum_position_error_m']==.0005
