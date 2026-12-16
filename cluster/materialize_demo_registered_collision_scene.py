"""Create an attributable collision-only integration of a verified rendered room.

Robot/object geometry and trajectories stay unchanged. Legacy static colliders
are superseded by per-part hulls derived from the editable parametric room.
This diagnostic integration does not accept motion or certify dynamics.
"""
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from demo_fit_room_proxies import build
from fit_demo_dreamcontrol_hands import belongs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'registration', 'room', 'verified_audit', 'destination'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    audit = json.loads(a.verified_audit.read_text())
    assert audit['complete'] and audit['rendered_room_geometry_checks']
    for path, digest in audit['input_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    paths = [a.source/n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    paths += [a.registration, a.room, a.verified_audit, Path(__file__), Path(__file__).with_name('demo_fit_room_proxies.py')]
    hashes = {str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    for f in (paths[0], paths[1], a.registration, a.room):
        assert audit['input_sha256'][str(f.resolve())] == hashes[str(f.resolve())]
    original = mujoco.MjModel.from_xml_path(str(paths[0]))
    pelvis, obj = original.body('pelvis').id, original.body('demo_object').id
    robot = [original.geom(g).name for g in range(original.ngeom)
             if belongs(original, int(original.geom_bodyid[g]), pelvis)
             and (original.geom_contype[g] or original.geom_conaffinity[g])]
    motion = np.load(paths[1]); model, room = build(paths[0], a.room, a.registration, motion['qpos'], robot, native_contacts=True)
    disabled = []
    for g in range(original.ngeom):
        body = int(original.geom_bodyid[g]); name = original.geom(g).name
        if not belongs(original, body, pelvis) and not belongs(original, body, obj):
            target = model.geom(name).id
            disabled.append(dict(name=name, previous_contype=int(model.geom_contype[target]),
                                 previous_conaffinity=int(model.geom_conaffinity[target])))
            model.geom_contype[target] = model.geom_conaffinity[target] = 0
    a.destination.mkdir(parents=True, exist_ok=False)
    scene_path = a.destination/'scene.xml'
    # Preserve source precision: mj_saveLastXML rounds mesh-related values and
    # failed the moving-geometry invariance check in the first diagnostic.
    tree = ET.ElementTree(ET.fromstring(room['source_xml']))
    contact = tree.getroot().find('contact'); removed = []
    disabled_names = {r['name'] for r in disabled}
    for geom in tree.getroot().iter('geom'):
        if geom.get('name') in disabled_names:
            geom.set('contype', '0'); geom.set('conaffinity', '0')
    if contact is not None:
        for pair in list(contact.findall('pair')):
            if pair.get('geom1') in disabled_names or pair.get('geom2') in disabled_names:
                removed.append(dict(pair.attrib)); contact.remove(pair)
    tree.write(scene_path, encoding='unicode')
    loaded = mujoco.MjModel.from_xml_path(str(scene_path))
    assert loaded.nq == original.nq and loaded.nv == original.nv
    # Independently reload the persisted XML and verify moving geometry and
    # kinematics, not merely the in-memory construction.
    for g in range(original.ngeom):
        body = int(original.geom_bodyid[g]); name = original.geom(g).name
        if belongs(original, body, pelvis) or belongs(original, body, obj):
            h = loaded.geom(name).id
            for field in ('geom_type', 'geom_size', 'geom_pos', 'geom_quat', 'geom_contype', 'geom_conaffinity'):
                assert np.allclose(getattr(original, field)[g], getattr(loaded, field)[h], atol=1e-8, rtol=0), (name, field)
    da, db = mujoco.MjData(original), mujoco.MjData(loaded)
    for frame in sorted({0, len(motion['qpos'])//2, len(motion['qpos'])-1}):
        da.qpos[:] = db.qpos[:] = motion['qpos'][frame]
        mujoco.mj_kinematics(original, da); mujoco.mj_kinematics(loaded, db)
        for body in range(original.nbody):
            if belongs(original, body, pelvis) or belongs(original, body, obj):
                target = loaded.body(original.body(body).name).id
                assert np.allclose(da.xpos[body], db.xpos[target], atol=1e-7, rtol=0)
                assert np.allclose(da.xmat[body], db.xmat[target], atol=1e-7, rtol=0)
    for name in ('g1_motion.npz', 'object_motion.npz'):
        (a.destination/name).symlink_to((a.source/name).resolve())
    for path, digest in hashes.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    report = dict(complete=True, accepted=False, motion_modified=False, visual_scene_modified=False,
                  input_sha256=hashes, disabled_legacy_static=disabled, removed_explicit_pairs=removed,
                  parametric_room_proxy_coverage=room['coverage'],
                  output_scene_sha256=hashlib.sha256(scene_path.read_bytes()).hexdigest(),
                  moving_geometry_and_sampled_kinematics_preserved=True,
                  limitations=['Per-part convex proxies can fill concavities; retain room parameters as authoritative assets.',
                               'Independent dense collision audit required. No motion or dynamics acceptance.'])
    (a.destination/'collision_scene_receipt.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(complete=True, static_geoms_superseded=len(disabled), room_parts=len(room['ids']))))


if __name__ == '__main__':
    main()
