"""Shared verified embodiment/contact construction for AnyTO motion solves."""
import numpy as np
from .runtime import upstream


def build_contact_model(e, folder, state, h):
    upstream()
    import casadi as ca
    from anyto.robot import Robot
    from anyto.dynamics import _quat_to_mat_sx
    from anyto.unified.spec import BodySpec, ContactSpec
    robot = Robot(e/'robot_spec.json', symmetrize=False, use_limit_overrides=False)
    obj = Robot(folder/'object_spec.json', symmetrize=False, use_limit_overrides=False)
    obj.iq = obj.iq.astype(int); obj.iv = obj.iv.astype(int)
    contacts = []; forces = {}

    def diamond(force, normals, rotation):
        rows = []
        for j, n in enumerate(normals):
            tangent = np.cross(n, [0, 0, 1] if abs(n[2]) < .9 else [1, 0, 0])
            tangent /= np.linalg.norm(tangent); other = np.cross(n, tangent)
            f = force[3*j:3*j+3]; normal = ca.dot(rotation@ca.DM(n), f)
            x, y = (ca.dot(rotation@ca.DM(t), f) for t in (tangent, other))
            rows += [.5*normal+sx*x+sy*y for sx, sy in ((1,1),(1,-1),(-1,1),(-1,-1))]
            rows.append(normal)
        return ca.vertcat(*rows)

    offset = 0
    for i, foot in enumerate(h['feet']):
        ids = tuple(robot.add_contact_frame(f'audit_sole_{i}_{j}', foot['body'], point)
                    for j, point in enumerate(foot['local_points']))
        surface = h['surfaces'][foot['surface']]
        # Preserve the seed's placement and 2mm support-position allowance.
        xy = np.asarray(foot['initial_targets'])[:, :2]+state['placement_xy'][:, 0]
        normals = [np.array([0., 0., 1.])]*len(ids)
        contacts.append(ContactSpec(name=f'foot_{i}', body='robot', kind='surface',
            frame_ids=ids, plane_point=surface['point'], plane_normal=surface['normal'],
            pos_tol=1e-6, pin_xy=tuple(map(tuple, xy)), pin_tol=.002,
            skip_start_fixed=False, skip_end_fixed_v=False, force_scale=1.,
            surface_cone_fn=lambda q, f, normals=normals: diamond(f, normals, ca.DM.eye(3))))
        forces[f'foot_{i}'] = state['foot_force'][offset:offset+3*len(ids)]
        offset += 3*len(ids)
    rf, of, normals = [], [], []
    for j, contact in enumerate(h['grasp_contacts']):
        patch = contact['patch']; uv = state['patch_offsets'][2*j:2*j+2, 0]
        point = np.asarray(patch['center'])+uv[0]*np.asarray(patch['tangent'])+uv[1]*np.asarray(patch['bitangent'])
        rf.append(robot.add_contact_frame(f'audit_finger_{j}', contact['body'], contact['robot_local_point']))
        of.append(obj.add_contact_frame(f'audit_grasp_{j}', h['object_body'], point))
        normals.append(np.asarray(patch['inward_normal']))
    def grasp_cone(q, f):
        rows = [diamond(f, normals, _quat_to_mat_sx(q[3:7]))]
        for side in ('left', 'right'):
            indices = [j for j,c in enumerate(h['grasp_contacts']) if c['body'].startswith(side)]
            rows.append(50.-sum(ca.sqrt(ca.sumsqr(f[3*j:3*j+3])+1e-12) for j in indices))
        return ca.vertcat(*rows)
    contacts.append(ContactSpec(name='grasp', body='robot', body_b='object', kind='coupled',
        frame_ids=tuple(rf), frame_ids_b=tuple(of), pos_tol=1e-5, cone_fn=grasp_cone,
        force_scale=1., skip_start_fixed=False, skip_end_fixed_v=False))
    forces['grasp'] = state['hand_force']
    bodies = tuple(BodySpec(name=name, robot=r, q_nom=state[name][:,0],
        use_symmetry_cost=False, use_non_pitch_cost=False, mirror_subspace=False)
        for name,r in (('robot',robot),('object',obj)))
    return robot, obj, contacts, forces, bodies
