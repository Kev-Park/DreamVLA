"""Regression: box-edge normals must follow separation and survive translation."""
import mujoco,numpy as np
from demo_grasp_contacts import wrench_contacts
normals=[]
for kind,z in [(kind,z) for kind in ['sphere','mesh'] for z in [0.,.001,1.234]]:
    asset='<asset><mesh name="probe" vertex="'+ ' '.join(str(v) for x in [-.001,.001] for y in [-.001,.001] for z0 in [-.001,.001] for v in [x,y,z0])+'"/></asset>' if kind=='mesh' else ''
    geom='type="mesh" mesh="probe"' if kind=='mesh' else 'type="sphere" size=".001"'
    position=1.0015 if kind=='mesh' else 1.001
    xml=f'''<mujoco>{asset}<worldbody>
    <body name="demo_object" pos="0 0 {z}"><geom type="box" size="1 1 1"/></body>
    <body name="left_hand_probe" pos="{position} 0 {z-position}"><geom {geom}/></body>
    </worldbody></mujoco>'''
    m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object')
    _,_,contacts=wrench_contacts(m,d,oid)
    assert len(contacts)==1,contacts
    normal=np.array(contacts[0]['force_normal'])
    np.testing.assert_allclose(normal,np.array([-1.,0.,1.])/np.sqrt(2),atol=1e-7)
    normals.append(normal)
np.testing.assert_allclose(normals,np.broadcast_to(normals[0],(6,3)),atol=1e-7)
print('PASS: analytic edge normal and rigid translation invariance')
