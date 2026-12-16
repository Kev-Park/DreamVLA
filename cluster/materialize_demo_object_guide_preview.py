"""Preview a clear object guide with unchanged robot; never accepts coupling."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'guide', 'destination'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    audit = json.loads((a.guide/'clearance.json').read_text())
    assert audit['complete'] and audit['max_penetration_m'] <= 1e-8
    for path, digest in audit['input_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    paths = [a.source/n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    paths += [a.guide/n for n in ('report.json', 'clearance.json', 'object_guide.npz')]
    hashes = {str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    guide_report = json.loads(paths[3].read_text())
    for f in paths[:3]:
        assert guide_report['input_sha256'][str(f.resolve())] == hashes[str(f.resolve())]
    original = dict(np.load(paths[2])); guide = np.load(paths[5])
    assert original['position'].shape == guide['position'].shape
    original.update(position=guide['position'], quaternion_wxyz=guide['quaternion_wxyz'])
    a.destination.mkdir(parents=True, exist_ok=False)
    parent = paths[1].resolve().parent
    for name in ('scene.xml', 'g1_motion.npz', 'human_parameters.npz', 'scene_parameters.json',
                 'retarget_receipt.json', 'hand_model.json', 'environment'):
        item = a.source/name if (a.source/name).exists() else parent/name
        if item.exists():
            (a.destination/name).symlink_to(item.resolve(), target_is_directory=item.is_dir())
    np.savez(a.destination/'object_motion.npz', **original)
    receipt = dict(candidate_only=True, accepted=False, preview_only=True,
                   input_sha256=hashes, robot_motion_modified=False, object_motion_modified=True,
                   output_motion_sha256=hashes[str(paths[1].resolve())],
                   output_object_sha256=hashlib.sha256((a.destination/'object_motion.npz').read_bytes()).hexdigest(),
                   limitations=['Unchanged robot has not been fitted to this object path.',
                                'Object/scene sampled clearance does not validate grasp or task semantics.'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')


if __name__ == '__main__':
    main()
