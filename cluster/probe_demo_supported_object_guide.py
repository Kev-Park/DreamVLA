"""Refit an internal object guide against registered room colliders and footage."""
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco
import numpy as np
import demo_observed_object_path_supported as demo_observed_object_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'registration', 'tracking', 'output', 'seed'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    paths = [a.source/n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz', 'collision_scene_receipt.json')]
    paths += [a.seed, a.seed.with_suffix('.json'), a.registration, a.tracking, Path(__file__), Path(demo_observed_object_path.__file__)]
    hashes = {str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    proof = json.loads(paths[3].read_text())
    assert proof['complete'] and proof['output_scene_sha256'] == hashes[str(paths[0].resolve())]
    m = mujoco.MjModel.from_xml_path(str(paths[0])); m.opt.disableflags = 0
    original_model=m
    tree=ET.parse(paths[0]);root=tree.getroot();contact=root.find('contact')
    if contact is None:contact=ET.SubElement(root,'contact')
    object_names=[m.geom(g).name for g in range(m.ngeom) if m.geom_bodyid[g]==m.body('demo_object').id]
    room_names=[row['geom_name'] for row in proof['parametric_room_proxy_coverage'] if row['status']=='convex_proxy']
    existing={frozenset((pair.get('geom1'),pair.get('geom2'))) for pair in contact.findall('pair')}
    added=0
    for obj_name in object_names:
        for room_name in room_names:
            if frozenset((obj_name,room_name)) not in existing:
                ET.SubElement(contact,'pair',geom1=obj_name,geom2=room_name,margin='.003')
                added+=1
    m=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));m.opt.disableflags=0
    assert m.nq==original_model.nq and m.ngeom==original_model.ngeom
    for field in ('geom_type','geom_size','geom_pos','geom_quat','geom_bodyid'):
        assert np.allclose(getattr(m,field),getattr(original_model,field),rtol=0,atol=1e-10)
    print(json.dumps(dict(explicit_object_room_pairs_added=added,geometry_preserved=True)),flush=True)
    q = np.load(paths[1])['qpos']; objects = dict(np.load(paths[2]))
    registration = json.loads(a.registration.read_text()); tracking = json.loads(a.tracking.read_text())
    seed_report=json.loads(a.seed.with_suffix('.json').read_text())
    assert seed_report['complete'] and seed_report['internal_seed_only']
    assert seed_report['seed_sha256']==hashlib.sha256(a.seed.read_bytes()).hexdigest()
    for path,digest in seed_report['input_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    seed_positions=np.load(a.seed)['position']
    a.output.mkdir(parents=True, exist_ok=False)
    positions, report = demo_observed_object_path.fit(m, q, objects, registration, tracking,
                        {'coverage': proof['parametric_room_proxy_coverage']},seed_positions=seed_positions)
    for path, digest in hashes.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    np.savez(a.output/'object_guide.npz', position=positions, quaternion_wxyz=objects['quaternion_wxyz'])
    report.update(seed_path=str(a.seed), initialization_only=True, complete=True, accepted_trajectory=False, input_sha256=hashes,
                  max_step_before_m=float(np.linalg.norm(np.diff(objects['position'], axis=0), axis=1).max()),
                  max_step_after_m=float(np.linalg.norm(np.diff(positions, axis=0), axis=1).max()),
                  scene_geometry_unchanged=True, explicit_object_room_pairs_added=added, robot_motion_not_updated=True)
    (a.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
