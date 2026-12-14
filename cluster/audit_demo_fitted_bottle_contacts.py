"""Evaluate a fitted parametric bottle along the unchanged recorded object track.

Diagnostic only: no motion, scene, or accepted baseline is overwritten. Each
adjacent pair of profile rings forms its own convex frustum, preserving neck
concavities instead of using one convex hull for the whole bottle.
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from fit_demo_dreamcontrol_hands import belongs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('motion', 'assembly', 'replay_receipt', 'destination'):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    files = [a.motion / n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    files += [a.assembly, a.replay_receipt]
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    replay = json.loads(a.replay_receipt.read_text())
    for path in files[:3]:
        expected = replay['input_sha256'].get(str(path.resolve()), replay['input_sha256'].get(str(path.absolute())))
        if expected != hashes[str(path.resolve())]:
            raise ValueError('Replay/source mismatch')
    assembly = json.loads(a.assembly.read_text())
    if assembly['camera'] != replay['camera']:
        raise ValueError('Camera mismatch')
    spec = assembly['reference_frame_task_object']
    if spec['type'] != 'bottle':
        raise ValueError('Expected bottle')
    rotation = np.asarray(replay['rigid_transform']['rotation'])
    translation = np.asarray(replay['rigid_transform']['translation'])
    original = mujoco.MjModel.from_xml_path(str(files[0]))
    data = mujoco.MjData(original)
    motions = np.load(files[1]); objects = np.load(files[2])
    qpos = motions['qpos']; fps = float(motions['fps'])
    if len(qpos) != len(objects['position']) or fps <= 0:
        raise ValueError('Invalid timebase/coverage')
    obj = original.body('demo_object').id
    mocap = int(original.body_mocapid[obj])
    if mocap < 0: raise ValueError('Expected mocap object')
    data.qpos[:] = qpos[0]
    data.mocap_pos[mocap] = objects['position'][0]
    data.mocap_quat[mocap] = objects['quaternion_wxyz'][0]
    mujoco.mj_kinematics(original, data)
    body_rotation = data.xmat[obj].reshape(3, 3).copy()
    body_position = data.xpos[obj].copy()
    # Fix geometry-to-mocap registration once at frame zero; no per-frame fitting.
    theta = np.arange(128) * (2 * np.pi / 128)
    rings = []; centered_rings = []
    for row in spec['profile']:
        world = np.column_stack((np.cos(theta) * row['radius_fraction'],
                                 np.sin(theta) * row['radius_fraction'],
                                 np.full(128, row['height_fraction'])))
        centered_rings.append(world * spec['height'] - [0., 0., spec['height']/2])
        world = world * spec['height'] + spec['base_position']
        old_world = (world - translation) @ rotation
        rings.append((old_world - body_position) @ body_rotation)
    tree = ET.parse(files[0]); root = tree.getroot()
    body = root.find(".//body[@name='demo_object']")
    if body is None or body.findall('body'): raise ValueError('Unsupported nested object')
    removed_names = {geom.get('name') for geom in body.findall('geom')}
    for geom in list(body.findall('geom')): body.remove(geom)
    # Explicit pairs refer to the removed cylinders. This read-only diagnostic
    # queries every nearby robot/frustum pair directly, independent of filters.
    contact = root.find('contact'); removed_pairs = 0
    if contact is not None:
        for pair in list(contact.findall('pair')):
            if pair.get('geom1') in removed_names or pair.get('geom2') in removed_names:
                contact.remove(pair); removed_pairs += 1
    asset = root.find('asset')
    if asset is None: asset = ET.SubElement(root, 'asset')
    for i in range(len(rings) - 1):
        name = f'fitted_bottle_frustum_{i}'
        vertices = np.concatenate(rings[i:i + 2])
        ET.SubElement(asset, 'mesh', name=name, vertex=' '.join(format(float(x), '.17g') for x in vertices.ravel()))
        ET.SubElement(body, 'geom', name=name, type='mesh', mesh=name,
                      rgba='.025 .13 .30 1', contype='1', conaffinity='1')
        centered_name = f'centered_bottle_frustum_{i}'
        ET.SubElement(asset, 'mesh', name=centered_name,
                      vertex=' '.join(format(float(x), '.17g') for x in np.concatenate(centered_rings[i:i+2]).ravel()))
        ET.SubElement(body, 'geom', name=centered_name, type='mesh', mesh=centered_name,
                      rgba='.025 .13 .30 1', contype='1', conaffinity='1')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    d = mujoco.MjData(model)
    if model.nq != original.nq or model.nbody != original.nbody:
        raise ValueError('Unexpected robot model change')
    bottle = [g for g in range(model.ngeom) if model.geom(g).name.startswith('fitted_bottle_frustum_')]
    centered_bottle = [g for g in range(model.ngeom) if model.geom(g).name.startswith('centered_bottle_frustum_')]
    pelvis = model.body('pelvis').id
    robot = [g for g in range(model.ngeom)
             if belongs(model, int(model.geom_bodyid[g]), pelvis)
             and (model.geom_contype[g] or model.geom_conaffinity[g])]
    original_bottle = [g for g in range(original.ngeom) if original.geom_bodyid[g] == obj]
    original_robot = [original.geom(model.geom(g).name).id for g in robot]
    worst = {}; samples = []; velocity = np.zeros(model.nv)
    for frame in range(len(qpos)):
        for fraction in ([0, .25, .5, .75] if frame + 1 < len(qpos) else [0]):
            q = qpos[frame].copy(); pos = objects['position'][frame].copy()
            quat = objects['quaternion_wxyz'][frame].copy()
            if fraction:
                mujoco.mj_differentiatePos(model, velocity, 1., qpos[frame], qpos[frame + 1])
                mujoco.mj_integratePos(model, q, velocity, fraction)
                pos = (1-fraction)*pos + fraction*objects['position'][frame+1]
                other = objects['quaternion_wxyz'][frame+1]
                quat = (1-fraction)*quat + fraction*(other if quat @ other >= 0 else -other)
            quat /= np.linalg.norm(quat)
            d.qpos[:] = q; d.mocap_pos[mocap] = pos; d.mocap_quat[mocap] = quat
            mujoco.mj_kinematics(model, d)
            data.qpos[:] = q; data.mocap_pos[mocap] = pos; data.mocap_quat[mocap] = quat
            mujoco.mj_kinematics(original, data)
            baseline_minimum = .1
            for g in original_robot:
                distances = np.linalg.norm(data.geom_xpos[original_bottle]-data.geom_xpos[g], axis=1)
                nearby = np.flatnonzero(distances <= original.geom_rbound[original_bottle]+original.geom_rbound[g]+.1)
                for index in nearby:
                    gap = float(mujoco.mj_geomDistance(original, data, g, original_bottle[index], .1, None))
                    if not np.isfinite(gap): raise ValueError('Nonfinite baseline gap')
                    baseline_minimum = min(baseline_minimum, gap)
            centered_minimum = .1
            for g in robot:
                distances = np.linalg.norm(d.geom_xpos[centered_bottle]-d.geom_xpos[g], axis=1)
                nearby = np.flatnonzero(distances <= model.geom_rbound[centered_bottle]+model.geom_rbound[g]+.1)
                for index in nearby:
                    gap = float(mujoco.mj_geomDistance(model, d, g, centered_bottle[index], .1, None))
                    if not np.isfinite(gap): raise ValueError('Nonfinite centered gap')
                    centered_minimum = min(centered_minimum, gap)
            minimum = .1
            for g in robot:
                distances = np.linalg.norm(d.geom_xpos[bottle]-d.geom_xpos[g], axis=1)
                nearby = np.flatnonzero(distances <= model.geom_rbound[bottle]+model.geom_rbound[g]+.1)
                for index in nearby:
                    gap = float(mujoco.mj_geomDistance(model, d, g, bottle[index], .1, None))
                    if not np.isfinite(gap): raise ValueError('Nonfinite gap')
                    minimum = min(minimum, gap)
                    if gap < 0:
                        name = model.geom(g).name
                        if -gap > worst.get(name, {}).get('depth_m', 0):
                            worst[name] = dict(depth_m=-gap, frame=frame, fraction=fraction,
                                               body=model.body(int(model.geom_bodyid[g])).name)
            samples.append(dict(frame=frame, fraction=fraction, minimum_robot_bottle_gap_m=minimum,
                                centered_minimum_robot_bottle_gap_m=centered_minimum,
                                original_minimum_robot_bottle_gap_m=baseline_minimum))
    for path in files:
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[str(path.resolve())]:
            raise ValueError('Source changed during audit')
    report = dict(complete=True, diagnostic_only=True, accepted=False,
                  input_sha256=hashes, frames=len(qpos), sampling_hz=4*fps,
                  samples=len(samples), frustums=len(bottle), radial_segments=128,
                  object_track_unchanged=True, robot_motion_unchanged=True,
                  fixed_geometry_registration_frame=0,
                  removed_obsolete_explicit_pairs=removed_pairs,
                  collision_query_method='Direct mj_geomDistance, independent of contact exclusions and explicit pair filters',
                  maximum_robot_bottle_penetration_m=max(0., -min(s['minimum_robot_bottle_gap_m'] for s in samples)),
                  samples_penetration_over_1mm=sum(s['minimum_robot_bottle_gap_m'] < -.001 for s in samples),
                  original_maximum_robot_bottle_penetration_m=max(0., -min(s['original_minimum_robot_bottle_gap_m'] for s in samples)),
                  original_samples_penetration_over_1mm=sum(s['original_minimum_robot_bottle_gap_m'] < -.001 for s in samples),
                  centered_maximum_robot_bottle_penetration_m=max(0., -min(s['centered_minimum_robot_bottle_gap_m'] for s in samples)),
                  centered_samples_penetration_over_1mm=sum(s['centered_minimum_robot_bottle_gap_m'] < -.001 for s in samples),
                  centered_variant='Same fitted dimensions/profile; axis along original mocap local Z, profile midpoint at original mocap origin. Diagnostic only, not source-outline fit.',
                  fitted_profile_midpoint_in_mocap_frame_m=((np.asarray(spec['base_position']) + [0,0,spec['height']/2] - translation) @ rotation - body_position).dot(body_rotation).tolist(),
                  fitted_profile_axis_in_mocap_frame=(np.array([0.,0.,1.]) @ rotation @ body_rotation).tolist(),
                  worst_pairs=worst,
                  limitations=['Geometry is registered to an approximate manual mask at one frame.',
                               'No force, grasp validity, task semantics or continuous-time certification.',
                               'Room contacts and visual replay are still pending; this is not a promoted candidate.',
                               'Distance at 0.1m is censored. Original robot colliders are used.'])
    a.destination.mkdir(parents=True, exist_ok=False)
    (a.destination/'contact_audit.json').write_text(json.dumps(report, indent=2))
    (a.destination/'samples.json').write_text(json.dumps(samples))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
