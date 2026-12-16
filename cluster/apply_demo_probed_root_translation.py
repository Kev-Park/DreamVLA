"""Materialize a diagnosed constant root translation for full independent review."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'probe', 'destination'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    probe = json.loads(a.probe.read_text())
    assert probe['complete'] and not probe['accepted_trajectory']
    for name, digest in probe['input_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
    paths = [a.source/n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    for f in paths:
        assert probe['input_sha256'][str(f.resolve())] == hashlib.sha256(f.read_bytes()).hexdigest()
    baseline = next(t for t in probe['trials'] if np.linalg.norm(t['world_horizontal_translation_m']) == 0)
    best = min(probe['trials'], key=lambda t: (t['max_lower_body_object_overlap_m'],
               t['max_all_robot_overlap_m'], np.linalg.norm(t['world_horizontal_translation_m'])))
    assert best['max_lower_body_object_overlap_m'] < baseline['max_lower_body_object_overlap_m']
    shift = np.asarray(best['local_translation_m'])
    assert np.linalg.norm(shift) < .2 and best['world_horizontal_translation_m'][2] == 0
    values = dict(np.load(paths[1])); q = values['qpos'].copy(); q[:, :3] += shift
    values.update(qpos=q, joint_positions=q[:, 7:]); values.pop('body_positions', None)
    a.destination.mkdir(parents=True, exist_ok=False)
    parent = paths[1].resolve().parent
    for name in ('scene.xml', 'object_motion.npz', 'human_parameters.npz', 'scene_parameters.json',
                 'retarget_receipt.json', 'hand_model.json', 'environment', 'contact_targets.json'):
        source = a.source/name if (a.source/name).exists() else parent/name
        if source.exists():
            (a.destination/name).symlink_to(source.resolve(), target_is_directory=source.is_dir())
    np.savez(a.destination/'g1_motion.npz', **values)
    receipt = dict(candidate_only=True, accepted=False, source=str(a.source),
        input_sha256={**probe['input_sha256'], str(a.probe.resolve()): hashlib.sha256(a.probe.read_bytes()).hexdigest()},
        output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
        translation=best, baseline=baseline, joints_scene_object_paths_timing_unchanged=True,
        rationale='Prior upper-body corrections retain lower-body intersections; constant registered horizontal root placement is a separate candidate.',
        limitations=['Coarse probe does not establish full clearance, support, reach or source fidelity.',
                     'Requires full collision, support, continuity, alignment and comparison-video review.'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
