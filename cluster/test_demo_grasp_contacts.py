"""Geometric controls for contact-direction and composite-object support audits."""
import unittest

import mujoco

from demo_grasp_contacts import gravity_supported, wrench_contacts


def scene(hand_positions, object_positions=(0.,)):
    # Spherical tips give unique closest points. Flat box patches have many
    # equivalent closest points and cannot validate a point-contact model.
    hands = ''.join(f'<body name="right_hand_tip{i}" pos="{x} 0 {z}"><geom type="sphere" size=".01" friction=".5 .01 .001"/></body>'
                    for i, (x, z) in enumerate(hand_positions))
    parts = ''.join(f'<geom name="part{i}" type="box" pos="{x} 0 0" size=".05 .05 .05" friction=".5 .01 .001"/>'
                    for i, x in enumerate(object_positions))
    xml = f'''<mujoco><option gravity="0 0 -9.81"/><worldbody>
    <body name="object" mocap="true"><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>{parts}</body>
    {hands}</worldbody></mujoco>'''
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, model.body('object').id


class ContactGeometryControls(unittest.TestCase):
    def test_opposed_external_contacts_support_gravity(self):
        model, data, oid = scene([(-.0605, 0.), (.0605, 0.)])
        _, _, contacts = wrench_contacts(model, data, oid)
        self.assertEqual(len(contacts), 2)
        self.assertTrue(gravity_supported(model, data, oid))

    def test_same_side_contacts_cannot_balance_lateral_force(self):
        model, data, oid = scene([(.0605, -.025), (.0605, .025)])
        _, _, contacts = wrench_contacts(model, data, oid)
        self.assertEqual(len(contacts), 2)
        self.assertFalse(gravity_supported(model, data, oid))

    def test_face_hidden_inside_composite_object_is_not_a_contact(self):
        # This hand sits just outside part0 but inside adjacent part1. The
        # positive part0 distance must not create an artificial support cone.
        model, data, oid = scene([(.0605, 0.)], object_positions=(0., .1))
        _, _, contacts = wrench_contacts(model, data, oid)
        self.assertEqual(contacts, [])
        self.assertFalse(gravity_supported(model, data, oid))


if __name__ == '__main__':
    unittest.main()
