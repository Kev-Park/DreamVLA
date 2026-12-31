"""A collision proxy must change geometry without changing robot inertial data."""
import itertools
import mujoco as mj
import numpy as np
from cluster.motion_pipeline.reference_diagnostics import native_hand_proxy


def test_body_local_hull_replaces_only_collision_shape():
    spec=mj.MjSpec.from_string('<mujoco><worldbody><body name="left_hand_middle_1_link"><freejoint/><inertial mass="2" pos=".01 .02 .03" diaginertia=".1 .2 .3"/><geom name="finger" type="box" size=".1 .1 .1"/><geom name="old_proxy" type="sphere" size=".15" pos="1 0 0"/></body></worldbody></mujoco>');old=spec.compile()
    vertices=(.2*np.array(list(itertools.product([-1.,1.],repeat=3)))).tolist();doc=dict(complete=True,schema='native_cooked_hand_collision_v1',rows=[dict(body='left_hand_middle_1_link',hulls=[dict(vertices_body=vertices)])])
    model=native_hand_proxy(spec,old,doc)
    for field in ['body_mass','body_inertia','body_ipos','body_iquat']:np.testing.assert_array_equal(getattr(model,field),getattr(old,field))
    assert model.ngeom==old.ngeom and not(model.geom_contype[1] or model.geom_conaffinity[1])
    data=mj.MjData(model);mj.mj_forward(model,data);mesh=model.geom_dataid[0];start=model.mesh_vertadr[mesh];count=model.mesh_vertnum[mesh];world=model.mesh_vert[start:start+count]@data.geom_xmat[0].reshape(3,3).T+data.geom_xpos[0]
    np.testing.assert_allclose(world.min(0),[-.2]*3,atol=1e-7);np.testing.assert_allclose(world.max(0),[.2]*3,atol=1e-7)
