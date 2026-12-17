"""AnyTO adapter: explicit moving objects, invariant checks, and fixed audit gates."""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import mujoco
from .spec import POLICY, digest

VENDOR = Path(__file__).resolve().parents[2] / 'contrib' / 'anymotion'


def upstream():
    proof = json.loads((VENDOR / 'UPSTREAM.json').read_text())
    for name, expected in proof['files'].items():
        if digest(VENDOR / name) != expected:
            raise ValueError('Vendored AnyTO drift: ' + name)
    sys.path.insert(0, str(VENDOR))
    import anyto
    return anyto, proof['commit']


def kinematics(model, data):
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)


def native_collision_pairs(opt, robot_root, object_body):
    object_id = opt.body(object_body).id
    # Honor native collision masks, explicit exclusions and parent/weld filters.
    # No hop-based blanket exclusions or expected-contact penetration exceptions.
    excluded = set(int(x) for x in opt.exclude_signature)
    pairs = []
    moving = set()
    root_id = opt.body(robot_root).id
    for b in range(1, opt.nbody):
        ancestor = b
        while ancestor and ancestor != root_id: ancestor = int(opt.body_parentid[ancestor])
        if ancestor == root_id or b == object_id: moving.add(b)
    for a in range(opt.ngeom):
        ba = int(opt.geom_bodyid[a]); wa = int(opt.body_weldid[ba])
        for b in range(a+1, opt.ngeom):
            bb = int(opt.geom_bodyid[b]); wb = int(opt.body_weldid[bb])
            if ba not in moving and bb not in moving: continue
            if not ((opt.geom_contype[a] & opt.geom_conaffinity[b]) or (opt.geom_contype[b] & opt.geom_conaffinity[a])): continue
            if wa == wb: continue
            if wa and wb and (opt.body_weldid[opt.body_parentid[wa]] == wb or opt.body_weldid[opt.body_parentid[wb]] == wa): continue
            if ((min(ba, bb) << 16) + max(ba, bb)) in excluded: continue
            pairs.append((a, b))
    for a, b in zip(opt.pair_geom1, opt.pair_geom2):
        pairs.append((min(int(a), int(b)), max(int(a), int(b))))
    pairs = sorted(set(pairs))
    return pairs


def make_problem(spec, output):
    source = Path(spec['source'])
    paths = [source / n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    paths += [Path(e['path']) for e in spec['evidence']]
    paths += [Path(a['cue']) for a in spec['anchors'] if a['cue']]
    hashes = {str(p.resolve()): digest(p) for p in paths}
    model = mujoco.MjModel.from_xml_path(str(paths[0]))
    values = dict(np.load(paths[1])); q = values['qpos']
    objects = dict(np.load(paths[2])); n = len(q)
    assert q.shape == (n, model.nq) and len(objects['position']) == n
    assert all(np.isfinite(x).all() for x in (q, objects['position'], objects['quaternion_wxyz']))
    assert np.allclose(np.linalg.norm(objects['quaternion_wxyz'], axis=1), 1, atol=1e-5)
    assert model.nmocap == 1, 'Explicit support currently covers one manipulated object'
    object_id = model.body(spec['object_body']).id
    mocap = int(model.body_mocapid[object_id]); assert mocap >= 0
    # Create an attributable optimization-only model; source XML is never edited.
    root = ET.parse(paths[0]).getroot()
    compiler = root.find('compiler')
    for element in root.iter():
        if 'file' in element.attrib:
            p = Path(element.get('file'))
            if not p.is_absolute():
                directory = ''
                if compiler is not None:
                    directory = compiler.get('meshdir' if element.tag == 'mesh' else 'texturedir', '') if element.tag in ('mesh', 'texture') else ''
                base = Path(directory)
                if not base.is_absolute(): base = paths[0].parent/base
                p = (base/p).resolve()
                if not p.is_file(): raise ValueError('Missing scene dependency: '+str(p))
                element.set('file', str(p))
            if p.is_file(): hashes[str(p.resolve())] = digest(p)
    body = next(b for b in root.iter('body') if b.get('name') == spec['object_body'])
    assert body.get('mocap') == 'true' and not body.findall('joint') and not body.findall('freejoint')
    body.attrib.pop('mocap')
    ET.SubElement(body, 'freejoint', name='motion_pipeline_object_free')
    xml = output / 'optimization_scene.xml'
    ET.ElementTree(root).write(xml, encoding='unicode')
    opt = mujoco.MjModel.from_xml_path(str(xml))
    assert opt.ngeom == model.ngeom and opt.nbody == model.nbody and opt.nq == model.nq + 7
    for field in ('geom_type', 'geom_size', 'geom_pos', 'geom_quat', 'geom_bodyid', 'body_mass', 'body_inertia', 'mesh_vert', 'mesh_face'):
        assert np.allclose(getattr(model, field), getattr(opt, field), atol=1e-12, rtol=0), field
    Q = np.tile(opt.qpos0, (n, 1)); mapping = []
    for j in range(model.njnt):
        name = model.joint(j).name
        if not name:
            assert model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
            old_body = int(model.jnt_bodyid[j]); body_name = model.body(old_body).name
            new_body = opt.body(body_name).id
            assert model.body_jntnum[old_body] == opt.body_jntnum[new_body] == 1
            new_j = int(opt.body_jntadr[new_body])
            assert opt.jnt_type[new_j] == mujoco.mjtJoint.mjJNT_FREE
        else:
            new_j = opt.joint(name).id
        width = 7 if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1
        if model.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            raise ValueError('Unsupported joint type')
        old, new = int(model.jnt_qposadr[j]), int(opt.jnt_qposadr[new_j])
        Q[:, new:new+width] = q[:, old:old+width]; mapping.append((old, new, width))
    oj = opt.joint('motion_pipeline_object_free').id; oa = int(opt.jnt_qposadr[oj])
    Q[:, oa:oa+3] = objects['position']; Q[:, oa+3:oa+7] = objects['quaternion_wxyz']
    d, od = mujoco.MjData(model), mujoco.MjData(opt)
    max_position = 0.; max_rotation = 0.
    for frame in range(n):
        d.qpos[:] = q[frame]; d.mocap_pos[mocap] = objects['position'][frame]; d.mocap_quat[mocap] = objects['quaternion_wxyz'][frame]
        od.qpos[:] = Q[frame]; kinematics(model, d); kinematics(opt, od)
        max_position = max(max_position, float(np.max(abs(d.geom_xpos-od.geom_xpos))), float(np.max(abs(d.xpos-od.xpos))))
        max_rotation = max(max_rotation, float(np.max(abs(d.geom_xmat-od.geom_xmat))))
    assert max_position < 1e-9 and max_rotation < 1e-9
    fixed = np.ones(opt.nv, dtype=bool)
    editable = []
    for j in range(opt.njnt):
        if opt.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE) and opt.joint(j).name.startswith(tuple(spec['adjustments']['editable_joint_prefixes'])):
            fixed[opt.jnt_dofadr[j]] = False; editable.append(opt.joint(j).name)
    assert editable
    pins = {}; anchor_rows = []
    for anchor in spec['anchors']:
        bid = opt.body(anchor['body']).id; f = int(anchor['frame'])
        assert 0 <= f < n
        od.qpos[:] = Q[f]; kinematics(opt, od)
        points = np.asarray(anchor['local_points'], dtype=float)
        assert points.ndim == 2 and points.shape[1] == 3
        world = points @ od.xmat[bid].reshape(3, 3).T + od.xpos[bid]
        weights = np.ones(n)
        if anchor['mode'] == 'object_relative':
            cue = json.loads(Path(anchor['cue']).read_text())
            if 'contact_weight' in cue: weights = np.asarray(cue['contact_weight'])
            else: weights = np.asarray(cue['weights'])[:, 0 if anchor['body'].startswith('left_') else 1]
            assert weights.shape == (n,) and np.all((weights >= 0) & (weights <= 1))
            local_object = (world-od.xpos[object_id]) @ od.xmat[object_id].reshape(3, 3)
        for frame in range(n):
            if anchor['mode'] == 'object_relative':
                od.qpos[:] = Q[frame]; kinematics(opt, od)
                targets = local_object @ od.xmat[object_id].reshape(3, 3).T + od.xpos[object_id]
            else: targets = world
            for point, target in zip(points, targets):
                if weights[frame] > 1e-5:
                    pins.setdefault(frame, []).append((bid, point, target, float(weights[frame])*1e5))
                    anchor_rows.append((frame, bid, point, target, float(weights[frame])))
    pairs = native_collision_pairs(opt, spec['robot_root'], spec['object_body'])
    return dict(model=model, opt=opt, Q=Q, mapping=mapping, values=values, objects=objects,
                fixed=fixed, pins=pins, anchor_rows=anchor_rows, pairs=pairs, hashes=hashes,
                preflight=dict(passed=True, frames=n, editable_joints=editable, collision_pairs=len(pairs),
                               maximum_geometry_position_difference_m=max_position,
                               maximum_geometry_rotation_difference=max_rotation,
                               scene_geometry_unchanged=True, object_path_explicit_and_locked=True,
                               root_locked=True, dynamics_status='not_evaluated',
                               actuator_count=int(model.nu),
                               dynamics_readiness='Requires registered gravity, validated effort/velocity limits and physical contact specification; kinematic MJCF alone is insufficient',
                               contact_targets='inherited hypothesis; not a grasp feasibility certificate'))


def audit(problem, Q):
    """Independent dense native-contact audit, including static-object narrow phase."""
    from anyto.refine import _prepare_pair_bounds, _active_candidate_pairs
    m = problem['opt']; d = mujoco.MjData(m); n = len(Q)
    pair_array, radii = _prepare_pair_bounds(m, problem['pairs'])
    fps = float(problem['values']['fps']); subdivisions = int(np.ceil(POLICY['sampling_hz']/fps))
    worst = dict(depth_m=0., frame=0, fraction=0., pair=None); samples = 0
    delta = np.zeros(m.nv)
    for frame in range(n):
        last = frame == n-1
        if not last: mujoco.mj_differentiatePos(m, delta, 1., Q[frame], Q[frame+1])
        for part in range(1 if last else subdivisions):
            fraction = part/subdivisions; d.qpos[:] = Q[frame]
            if not last: mujoco.mj_integratePos(m, d.qpos, delta, fraction)
            kinematics(m, d); samples += 1
            for a, b in _active_candidate_pairs(m, d, pair_array, radii, .001):
                gap = float(mujoco.mj_geomDistance(m, d, int(a), int(b), .001, None))
                if -gap > worst['depth_m']:
                    worst = dict(depth_m=-gap, frame=frame, fraction=fraction, pair=[m.geom(int(a)).name, m.geom(int(b)).name])
    maximum_anchor = 0.; anchor_by_body = {}
    for frame, body, local, target, weight in problem['anchor_rows']:
        if weight < .95: continue
        d.qpos[:] = Q[frame]; kinematics(m, d)
        error = np.linalg.norm(d.xpos[body]+d.xmat[body].reshape(3, 3)@local-target)
        maximum_anchor = max(maximum_anchor, float(error))
        name=m.body(body).name
        if float(error) > anchor_by_body.get(name, {}).get('error_m', -1):
            anchor_by_body[name]=dict(error_m=float(error),frame=int(frame))
    changed = []; locked_error = 0.
    limit_violation = 0.
    for joint in range(m.njnt):
        if m.jnt_limited[joint] and m.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE:
            positions = Q[:, m.jnt_qposadr[joint]]
            lower, upper = m.jnt_range[joint]
            limit_violation = max(limit_violation, float(np.max(lower-positions)), float(np.max(positions-upper)))
    velocities = []
    for previous, current in zip(Q[:-1], Q[1:]):
        mujoco.mj_differentiatePos(m, delta, 1./fps, previous, current)
        velocities.append(delta[~problem['fixed']].copy())
    velocities = np.asarray(velocities)
    free_body_continuity = {}
    for joint in range(m.njnt):
        if m.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE: continue
        address = int(m.jnt_qposadr[joint])
        steps = np.linalg.norm(np.diff(Q[:,address:address+3],axis=0),axis=1)
        free_body_continuity[m.body(int(m.jnt_bodyid[joint])).name] = dict(
            maximum_translation_step_m=float(steps.max()) if len(steps) else 0.,
            maximum_linear_speed_m_s=float(steps.max()*fps) if len(steps) else 0.,
            step_start_frame=int(steps.argmax()) if len(steps) else 0)
    for original, candidate in zip(problem['Q'], Q):
        mujoco.mj_differentiatePos(m, delta, 1., original, candidate)
        changed.append(float(np.max(abs(delta[~problem['fixed']]))))
        locked_error = max(locked_error, float(np.max(abs(delta[problem['fixed']]))))
    return dict(maximum_penetration_m=worst['depth_m'], worst_collision=worst,
                samples=samples, sampling_hz=fps*subdivisions,
                maximum_anchor_error_m=maximum_anchor, maximum_joint_change_rad=max(changed),
                anchor_error_by_body=anchor_by_body,
                free_body_continuity=free_body_continuity,
                maximum_joint_limit_violation_rad=limit_violation,
                maximum_editable_joint_speed_rad_s=float(np.max(abs(velocities))) if len(velocities) else 0.,
                maximum_editable_joint_acceleration_rad_s2=float(np.max(abs(np.diff(velocities, axis=0)))*fps) if len(velocities)>1 else 0.,
                locked_coordinate_error=locked_error, continuous_time_certificate=False)
