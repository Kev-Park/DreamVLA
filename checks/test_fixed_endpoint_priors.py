import numpy as np
from scipy.spatial.transform import Rotation
from cluster.motion_pipeline.fixed_endpoint_priors import align


def test_fixed_world_placement_does_not_move_loaded_targets():
    t=np.arange(121)/30;B=np.tile(np.eye(3),(len(t),1,1));p=np.c_[t,t*0,t*0]
    values=dict(left_position_world=p,left_rotation_world=B,finger_physical_target=np.ones((len(t),14)))
    poses=[(p[0]+[.09,-.02,0.],Rotation.from_rotvec([0.,0.,.1]).as_matrix()),(p[-1]+[-.02,.03,0.],Rotation.from_rotvec([0.,0.,-.1]).as_matrix())]
    out,evidence=align(values,t,30,90,110,dict(left=poses))
    for k,i in [(0,0),(1,-1)]:
        np.testing.assert_allclose(out['left_position_world'][i],poses[k][0],atol=1e-14)
        np.testing.assert_allclose(out['left_rotation_world'][i],poses[k][1],atol=1e-14)
    np.testing.assert_array_equal(out['left_position_world'][30:91],p[30:91])
    np.testing.assert_array_equal(out['finger_physical_target'],values['finger_physical_target'])
    np.testing.assert_array_equal(values['left_position_world'],p)
    assert evidence['qualification_inherited'] is False
