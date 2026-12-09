"""Isolate pre-collision-fit human poses for image and scene diagnostics.

Never promotes a result or changes source files. The robot and object tracks
are retained only as scene context and are NOT newly retargeted to these poses.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('destination', type=Path)
p.add_argument('--clips', type=int, nargs='+', choices=range(1, 7), default=[1, 2, 3, 4, 5, 6])
a = p.parse_args()
a.destination.mkdir(parents=True, exist_ok=False)
root = Path.home() / 'kevin/eval_videos'
scripts = Path(__file__).resolve().parent
for clip in dict.fromkeys(a.clips):
    name = f'clip{clip:02d}'
    scene = root / 'demo_reconstruction_v12' / name
    original = root / 'demo_reconstruction_v3' / name / 'human_parameters.npz'
    target = a.destination / name
    target.mkdir()
    human = np.load(original)
    previous = np.load(scene / 'human_parameters.npz')
    assert len(human['incam_body_pose']) == len(previous['incam_body_pose'])
    assert np.array_equal(human['K_fullimg'], previous['K_fullimg'])
    # Link unchanged assets, never copy stale audit or fitting receipts.
    for item in scene.iterdir():
        if item.is_dir() or item.suffix in ['.xml', '.obj', '.mtl', '.png', '.jpg'] or item.name in [
                'g1_motion.npz', 'object_motion.npz', 'scene_parameters.json', 'hand_model.json']:
            (target / item.name).symlink_to(item.resolve(), target_is_directory=item.is_dir())
    shutil.copy2(original, target / 'human_parameters.npz')
    meta = json.loads((scene / 'retarget_receipt.json').read_text())
    meta['method'] = 'Diagnostic pre-repair human pose restoration; robot/object unchanged context only'
    meta['candidate_only'] = True
    meta['limitations'] = ['Human/robot pairing is not a new retargeting result.',
                           'No collision, grasp, semantic, or physical validity established.']
    (target / 'retarget_receipt.json').write_text(json.dumps(meta, indent=2))
    receipt = dict(candidate_only=True, human_source=str(original), scene_source=str(scene),
                   robot_and_object_unchanged=True, automatically_promoted=False,
                   input_sha256={str(q): hashlib.sha256(q.read_bytes()).hexdigest() for q in
                                  [original, scene / 'human_parameters.npz', scene / 'scene.xml',
                                   scene / 'retarget_receipt.json', scene / 'object_motion.npz']})
    (target / 'comparison_provenance.json').write_text(json.dumps(receipt, indent=2))
    for command in [
        [sys.executable, str(scripts / 'audit_demo_pose_image_alignment.py'), str(target),
         str(target / 'image_audit'), '--clip', str(clip)],
        [sys.executable, str(scripts / 'audit_demo_human_scene_mesh.py'), str(target)],
    ]:
        result = subprocess.run(command)
        if result.returncode:
            raise RuntimeError(f'Diagnostic subprocess failed: {command} exit={result.returncode}')
    print('COMPARISON_AUDITS_COMPLETE', clip, flush=True)
