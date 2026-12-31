import numpy as np
import mujoco as mj
from cluster.motion_pipeline.propose_carried_object_clearance import broad_phase_pairs


def test_mocap_room_query_does_not_depend_on_filtered_static_contacts():
    model=mj.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="floor" type="plane" size="3 3 .1"/>
      <body name="object" mocap="true" pos="0 0 .5015">
        <geom name="box" type="box" size=".1 .1 .5"/>
      </body></worldbody></mujoco>''')
    data=mj.MjData(model);mj.mj_forward(model,data)
    assert data.ncon==0  # Two static/mocap bodies do not generate contacts.
    obj=np.array([model.geom('box').id]);room=np.array([model.geom('floor').id])
    pairs=broad_phase_pairs(model,data,obj,room)
    np.testing.assert_array_equal(pairs,[[0,0]])
    gap=mj.mj_geomDistance(model,data,int(obj[0]),int(room[0]),1.,None)
    assert abs(gap-.0015)<1e-9
    assert gap<.015  # An empty contact list would miss the safety-tube deficit.
