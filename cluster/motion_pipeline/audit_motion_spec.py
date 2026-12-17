"""Check a feasible contact seed through AnyTO's time-coupled MotionSpec compiler.

Repeats one pose for two intervals; this is an integration audit, not recovered
motion, an optimized candidate, or evidence of controller execution.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .runtime import upstream
from .spec import digest
from .actuator_bounds import apply_native_force_ranges


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('embodiment', type=Path)
    p.add_argument('contacts', type=Path)
    p.add_argument('seed', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args(); upstream()
    import casadi as ca
    from anyto.robot import Robot
    from anyto.dynamics import _quat_to_mat_sx
    from anyto.unified.spec import BodySpec, ContactSpec, PhaseSpec, MotionSpec
    from anyto.unified.compiler import compile_motion, pack_initial_guess

    e, folder, seed = (x.expanduser() for x in (a.embodiment, a.contacts, a.seed))
    out = a.output.expanduser(); out.mkdir(parents=True, exist_ok=False)
    report = json.loads((seed.parent/'report.json').read_text())
    if not report['solver']['ok'] or report['native_penetrations']:
        raise ValueError('MotionSpec audit requires a converged, native-clear seed')
    if report['clearance']['maximum_omitted_vertex_violation_m'] > 1e-7:
        raise ValueError('Unverified omitted vertices')
    state = dict(np.load(seed)); hpath = folder/'contact_hypothesis.json'
    h = json.loads(hpath.read_text())
    robot = Robot(e/'robot_spec.json', symmetrize=False, use_limit_overrides=False)
    obj = Robot(folder/'object_spec.json', symmetrize=False, use_limit_overrides=False)
    obj.iq = obj.iq.astype(int); obj.iv = obj.iv.astype(int)
    contacts = []; forces = {}; start = time.monotonic()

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
    spec = MotionSpec(name='static_seed_compiler_audit', bodies=bodies,
        phases=(PhaseSpec(name='hold', n=2, T=(.2,.2), contacts=tuple(contacts)),))
    compiled = compile_motion(spec)
    limits = json.loads((e/'required_force_ranges.json').read_text())
    actuator_audit = apply_native_force_ranges(compiled, 'robot', limits)
    guess = [dict(T=.2, bodies={name:dict(Q=np.repeat(state[name],3,axis=1),
        V=np.zeros((r.nv,3)), A=np.zeros((r.nv,3))) for name,r in (('robot',robot),('object',obj))},
        contacts={name:dict(F=np.repeat(f,3,axis=1)) for name,f in forces.items()})]
    x = pack_initial_guess(compiled, guess, u_clip=1.)
    failures = []; worst = 0.; count = 0
    for i,(fun, indices, lo, hi, cost, params) in enumerate(compiled.nlp.blocks):
        if cost: continue
        values = np.asarray(fun.map(indices.shape[1])(x[indices], params) if params is not None
                            else fun.map(indices.shape[1])(x[indices]))
        if not np.isfinite(values).all(): raise ValueError(f'Nonfinite block {i}')
        violation = float(np.maximum(np.maximum(lo-values, values-hi), 0).max(initial=0))
        count += values.size; worst = max(worst, violation)
        if violation > 1e-6: failures.append(dict(block=i, maximum_violation=violation))
    lower, upper = np.concatenate(compiled.nlp.lbx), np.concatenate(compiled.nlp.ubx)
    bound_error = float(np.maximum(np.maximum(lower-x, x-upper), 0).max(initial=0))
    result = dict(purpose='Time-coupled compiler integration audit; repeated static seed only',
        passed=not failures and bound_error<=1e-6, variables=compiled.nlp.nx,
        checked_constraint_values=count, maximum_constraint_violation=worst,
        maximum_variable_bound_violation=bound_error, failures=failures,
        actuator_audit=actuator_audit, wall_seconds=time.monotonic()-start,
        input_sha256={str(p):digest(p) for p in (seed,seed.parent/'report.json',hpath)},
        motion_generated=False, accepted=False,
        limitations=['Static repetition is not the source task.',
                    'No trajectory collision constraints or visual acceptance established.',
                    'No optimizer or controller playback run.'])
    (out/'audit.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result),flush=True)


if __name__ == '__main__': main()
