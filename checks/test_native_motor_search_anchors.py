"""A revised physical pose must not hide its measured donor command."""
import numpy as np
from cluster.motion_pipeline.native_grasp_search import motor_search_anchors


def test_donor_outside_small_local_box_is_represented_exactly():
    center=np.linspace(-.8,.8,14);donor=center.copy();donor[3]+=1.1;donor[8]-=.7
    pools=[[dict(motor_reference=center.tolist(),loaded_contact_hypothesis=dict(motor_search_seed=dict(previous_absolute_motor_reference=donor.tolist())))]]
    anchors,low,high=motor_search_anchors(pools)
    np.testing.assert_allclose(center+anchors[0],donor,atol=1e-15)
    assert (low<=0.).all() and (high>=0.).all()
    assert (anchors[0]>=low).all() and (anchors[0]<=high).all()
    assert low[8]<-.7 and high[3]>1.1


def test_missing_donor_keeps_original_local_search_bounds():
    anchors,low,high=motor_search_anchors([[dict(motor_reference=[0.]*14)] for _ in range(6)])
    np.testing.assert_array_equal(anchors,np.zeros((6,14)))
    np.testing.assert_array_equal(low,np.full(14,-.15))
    np.testing.assert_array_equal(high,np.full(14,.15))
