"""Recover a preserved numerical-polish seed without modifying old segments."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('source', type=Path)
p.add_argument('destination', type=Path)
a = p.parse_args()
src = a.source.resolve()
out = a.destination.resolve()
saved = np.load(src/'physical_polish_failed.npz')
frame = int(saved['frame'])
failure = json.loads((src/'physical_polish_failure.json').read_text())
assert frame == failure['frame']
motion = dict(np.load(src/'g1_motion.npz'))
assert saved['qpos'].shape == motion['qpos'][frame].shape and np.isfinite(saved['qpos']).all()
out.mkdir(parents=True, exist_ok=False)
seed = out/'seed'/src.name
seed.mkdir(parents=True)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz',
             'object_motion.npz','hand_model.json','manual_path_edits.json','object_scene_audit.json',
             'approach_wrist_targets.npz']:
    if (src/name).exists():
        shutil.copy2(src/name, seed/name)
(seed/'environment').symlink_to((src/'environment').resolve(), target_is_directory=True)
shutil.copy2(src.parent/'shared_scene.json', seed.parent/'shared_scene.json')
before = motion['qpos'][frame].copy()
motion['qpos'][frame] = saved['qpos']
motion.update(root_translation=motion['qpos'][:,:3], root_quaternion_wxyz=motion['qpos'][:,3:7],
              joint_positions=motion['qpos'][:,7:])
for key in ['body_positions','fit_errors_m','orientation_errors_radians']:
    motion.pop(key, None)
np.savez(seed/'g1_motion.npz', **motion)
receipt = dict(source=str(src), frame=frame, candidate_only=True, no_automatic_merge=True,
               maximum_qpos_component_change=float(np.max(np.abs(before-saved['qpos']))),
               input_sha256={name: hashlib.sha256((src/name).read_bytes()).hexdigest() for name in
                             ['physical_polish_failed.npz','g1_motion.npz','scene.xml','object_motion.npz']})
(out/'recovery_receipt.json').write_text(json.dumps(receipt, indent=2))
scripts = Path(__file__).resolve().parent

def run(script, folder, *args):
    result = subprocess.run([sys.executable, str(scripts/script), str(folder), *map(str,args)])
    return result.returncode

assert run('audit_demo_trajectory_collisions.py', seed, '--frame-range',frame,frame) == 0
assert run('audit_demo_grasp_wrench.py', seed, '--frame',frame) == 0
candidate = out/'candidate'/src.name
code = run('repair_demo_crate.py', seed, candidate, '--only-frame',frame)
(out/'retry_result.json').write_text(json.dumps(dict(frame=frame, exit_code=code, candidate=str(candidate)), indent=2))
if code:
    raise RuntimeError('Same-recipe single-frame retry failed; sources preserved, no merge')
assert run('audit_demo_trajectory_collisions.py', candidate, '--frame-range',frame,frame) == 0
assert run('audit_demo_grasp_wrench.py', candidate, '--frame',frame) == 0
assert run('audit_demo_crate_contacts.py', candidate, '--frame',frame) == 0
print('CRATE_SINGLE_FRAME_RETRY_AUDITED',frame,flush=True)
