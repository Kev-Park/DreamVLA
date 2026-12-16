"""Refit an internal object guide against registered room colliders and footage."""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
import demo_observed_object_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'registration', 'tracking', 'output'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    paths = [a.source/n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz', 'collision_scene_receipt.json')]
    paths += [a.registration, a.tracking, Path(__file__), Path(demo_observed_object_path.__file__)]
    hashes = {str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    proof = json.loads(paths[3].read_text())
    assert proof['complete'] and proof['output_scene_sha256'] == hashes[str(paths[0].resolve())]
    m = mujoco.MjModel.from_xml_path(str(paths[0])); m.opt.disableflags = 0
    q = np.load(paths[1])['qpos']; objects = dict(np.load(paths[2]))
    registration = json.loads(a.registration.read_text()); tracking = json.loads(a.tracking.read_text())
    a.output.mkdir(parents=True, exist_ok=False)
    positions, report = demo_observed_object_path.fit(m, q, objects, registration, tracking,
                        {'coverage': proof['parametric_room_proxy_coverage']})
    for path, digest in hashes.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    np.savez(a.output/'object_guide.npz', position=positions, quaternion_wxyz=objects['quaternion_wxyz'])
    report.update(complete=True, accepted_trajectory=False, input_sha256=hashes,
                  max_step_before_m=float(np.linalg.norm(np.diff(objects['position'], axis=0), axis=1).max()),
                  max_step_after_m=float(np.linalg.norm(np.diff(positions, axis=0), axis=1).max()),
                  scene_geometry_unchanged=True, robot_motion_not_updated=True)
    (a.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
