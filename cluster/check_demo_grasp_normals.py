"""Regression: box-edge normals must follow separation and survive translation."""
import mujoco,numpy as np
from demo_grasp_contacts import wrench_contacts
normals=[]
for z in [0.,.001,1.234]:
    xml=f'''<mujoco><worldbody>
    <body name="demo_object" pos="0 0 {z}"><geom type="box" size="1 1 1"/></body>
    <body name="left_hand_probe" pos="1.001 0 {z-1.001}"><geom type="sphere" size=".001"/></body>
    </worldbody></mujoco>'''
    m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object')
    _,_,contacts=wrench_contacts(m,d,oid)
    assert len(contacts)==1,contacts
    normal=np.array(contacts[0]['force_normal'])
    np.testing.assert_allclose(normal,np.array([-1.,0.,1.])/np.sqrt(2),atol=1e-7)
    normals.append(normal)
np.testing.assert_allclose(normals,np.broadcast_to(normals[0],(3,3)),atol=1e-7)
print('PASS: analytic edge normal and rigid translation invariance')
