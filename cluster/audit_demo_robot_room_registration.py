"""Read-only robot/object diagnostic against a rebuilt room's floor/tabletop.

The camera-derived rigid transform is evaluated, never applied to saved motion.
This is not a whole-room collision certificate or an accepted integration.
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from demo_box_separation import box_separation
from fit_demo_dreamcontrol_hands import belongs


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('motion', 'assembly', 'destination'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    paths = [a.motion / n for n in ('scene.xml', 'g1_motion.npz',
                                   'object_motion.npz', 'retarget_receipt.json')]
    paths.append(a.assembly)
    hashes = {str(x.resolve()): digest(x) for x in paths}
    meta = json.loads(paths[3].read_text())
    assembly = json.loads(a.assembly.read_text())
    camera = assembly['camera']
    if not np.allclose(camera['intrinsics'], meta['camera_intrinsics'], atol=1e-6, rtol=0):
        raise ValueError('Different intrinsics: rigid registration would change image projection')
    source_image = a.motion / 'source_start.png'
    if source_image.exists() and digest(source_image) != assembly['source_sha256']:
        raise ValueError('Source-frame identity mismatch')
    old_r = np.asarray(meta['camera_to_robotworld_rotation'])
    new_r = np.asarray(camera['camera_to_world_rotation'])
    rotation = new_r @ old_r.T
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0):
        raise ValueError('Camera registration is not rigid')
    # Remove only numerical nonorthogonality before constructing a quaternion.
    rotation = Rotation.from_matrix(rotation).as_matrix()
    translation = np.asarray(camera['position']) - rotation @ meta['camera_position']
    inverse = rotation.T
    quaternion = Rotation.from_matrix(inverse).as_quat()[[3, 0, 1, 2]]
    table = assembly['table']
    scale = table['width'] / 1.525
    table_center = np.array([0., 0., table['height'] - .012 * scale])
    tree = ET.parse(paths[0])
    world = tree.getroot().find('worldbody')
    fmt = lambda v: ' '.join(map(str, v))
    for name, kind, center, size in (
        ('registration_floor', 'plane', np.zeros(3), [0, 0, .1]),
        ('registration_tabletop', 'box', table_center,
         [table['length'] / 2, table['width'] / 2, .012 * scale]),
    ):
        if world.find(f".//geom[@name='{name}']") is not None:
            raise ValueError('Diagnostic geometry name already exists')
        ET.SubElement(world, 'geom', name=name, type=kind,
                      pos=fmt(inverse @ (center - translation)), quat=fmt(quaternion),
                      size=fmt(size), contype='0', conaffinity='0')
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding='unicode'))
    data = mujoco.MjData(model)
    motion = np.load(paths[1]); objects = np.load(paths[2])
    qpos = motion['qpos']; fps = float(motion['fps'])
    if not np.isfinite(fps) or fps <= 0 or qpos.shape[1] != model.nq:
        raise ValueError('Invalid timebase or robot dimensions')
    if len(qpos) != len(objects['position']) or len(qpos) != len(objects['quaternion_wxyz']):
        raise ValueError('Object/robot coverage mismatch')
    for values in (qpos, objects['position'], objects['quaternion_wxyz']):
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite trajectory')
    pelvis = model.body('pelvis').id
    obj = model.body('demo_object').id
    mocap = int(model.body_mocapid[obj])
    if mocap < 0:
        raise ValueError('Expected explicitly tracked mocap object')
    tracked = [g for g in range(model.ngeom)
               if (belongs(model, int(model.geom_bodyid[g]), pelvis)
                   or belongs(model, int(model.geom_bodyid[g]), obj))
               and (model.geom_contype[g] or model.geom_conaffinity[g])]
    surfaces = [model.geom(n).id for n in ('registration_floor', 'registration_tabletop')]
    if not tracked:
        raise ValueError('No collidable robot/object geometry')
    velocity = np.zeros(model.nv)
    rows = []; worst = {}
    for frame in range(len(qpos)):
        for fraction in ([0, .25, .5, .75] if frame + 1 < len(qpos) else [0]):
            data.qpos[:] = qpos[frame]
            position = objects['position'][frame].copy()
            quat = objects['quaternion_wxyz'][frame].copy()
            if fraction:
                mujoco.mj_differentiatePos(model, velocity, 1., qpos[frame], qpos[frame + 1])
                mujoco.mj_integratePos(model, data.qpos, velocity, fraction)
                position = (1 - fraction) * position + fraction * objects['position'][frame + 1]
                other = objects['quaternion_wxyz'][frame + 1]
                other = other if quat @ other >= 0 else -other
                quat = (1 - fraction) * quat + fraction * other
            quat /= np.linalg.norm(quat)
            data.mocap_pos[mocap] = position; data.mocap_quat[mocap] = quat
            mujoco.mj_kinematics(model, data)
            depths = dict(registration_floor=0., registration_tabletop=0.)
            for surface in surfaces:
                for geom in tracked:
                    if model.geom_type[geom] == model.geom_type[surface] == mujoco.mjtGeom.mjGEOM_BOX:
                        gap, _ = box_separation(data.geom_xpos[geom], data.geom_xmat[geom].reshape(3, 3), model.geom_size[geom],
                                                data.geom_xpos[surface], data.geom_xmat[surface].reshape(3, 3), model.geom_size[surface])
                    else:
                        gap = float(mujoco.mj_geomDistance(model, data, geom, surface, .02, None))
                    if not np.isfinite(gap):
                        raise ValueError('Nonfinite distance query')
                    surface_name = model.geom(surface).name
                    depths[surface_name] = max(depths[surface_name], -gap)
                    if gap < 0:
                        key = f'{model.geom(geom).name or geom} / {surface_name}'
                        if -gap > worst.get(key, {}).get('depth_m', 0):
                            worst[key] = dict(depth_m=float(-gap), frame=frame,
                                              fraction=fraction, body=model.body(int(model.geom_bodyid[geom])).name)
            rows.append(dict(frame=frame, fraction=fraction, **depths))
    for path in paths:
        if digest(path) != hashes[str(path.resolve())]:
            raise ValueError('Input changed during audit')
    report = dict(complete=True, frames=len(qpos), samples=len(rows), sampling_hz=fps * 4,
                  input_sha256=hashes, source_frame_identity_checked=source_image.exists(),
                  rigid_transform=dict(rotation=rotation.tolist(), translation=translation.tolist()),
                  tracked_geoms=[model.geom(g).name or str(g) for g in tracked],
                  collision_geometry_types=sorted({int(model.geom_type[g]) for g in tracked}),
                  maximum_depth_m={name: max(r[name] for r in rows) for name in depths},
                  samples_over_1mm={name: sum(r[name] > .001 for r in rows) for name in depths},
                  worst_pairs=worst, motion_and_scene_files_unchanged=True,
                  accepted_integration=False,
                  scope='Camera-derived rigid registration; direct collider queries against rebuilt tabletop and infinite floor only',
                  limitations=['No underframe, border, other room assets, self-collision or grasp-force validation.',
                               'Uses collidable robot/object geometry, not visual mesh surfaces; mesh queries use MuJoCo convex hulls.',
                               'Direct pairs bypass contact filtering for these diagnostic surfaces; no geometry inflation.',
                               'Four samples per frame interval are not continuous-time certification.',
                               'No physical root relocation or motion adaptation has been performed.'])
    a.destination.mkdir(parents=True, exist_ok=False)
    (a.destination / 'registration_audit.json').write_text(json.dumps(report, indent=2))
    (a.destination / 'sample_depths.json').write_text(json.dumps(rows))
    print(json.dumps({k: report[k] for k in ('complete', 'frames', 'samples', 'maximum_depth_m', 'samples_over_1mm')}), flush=True)


if __name__ == '__main__':
    main()
