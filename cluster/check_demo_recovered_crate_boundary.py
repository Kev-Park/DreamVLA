"""Check a repaired frame against its neighbor preserved by a stopped fit."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('repaired', type=Path)
p.add_argument('stopped', type=Path)
p.add_argument('destination', type=Path)
p.add_argument('--frame', type=int, required=True)
a = p.parse_args()
src, old, dst = a.repaired.resolve(), a.stopped.resolve(), a.destination.resolve()
first, last = a.frame, a.frame + 1
repair = json.loads((src/'wholebody_repair_audit.json').read_text())
assert repair['candidate_valid']
row = next(x for x in repair['frames'] if x['frame'] == first)
neighbor = next(x for x in json.loads((old/'repair_rows.json').read_text()) if x['frame'] == last)
for value in [row, neighbor]:
    assert value['max_penetration_m'] <= 1e-8 and value['foot_error_m'] <= .005 and value['held_grasp_pass']
for name in ['scene.xml','retarget_receipt.json','human_parameters.npz','object_motion.npz']:
    assert hashlib.sha256((src/name).read_bytes()).digest() == hashlib.sha256((old/name).read_bytes()).digest()
archive = old/'repair_failed_frame.npz'
saved = np.load(archive)
assert int(saved['failed_frame']) == first
motion = dict(np.load(src/'g1_motion.npz'))
motion['qpos'][last] = saved['qpos'][last]
motion.update(root_translation=motion['qpos'][:,:3], root_quaternion_wxyz=motion['qpos'][:,3:7],
              joint_positions=motion['qpos'][:,7:])
motion.pop('body_positions', None)
dst.mkdir(parents=True, exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz',
             'object_motion.npz','hand_model.json','manual_path_edits.json','object_scene_audit.json',
             'bimanual_grasp_candidate.json']:
    if (src/name).exists():
        shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(), target_is_directory=True)
shutil.copy2(src.parent/'shared_scene.json', dst.parent/'shared_scene.json')
np.savez(dst/'g1_motion.npz', **motion)
(dst/'repair_rows.json').write_text(json.dumps([row,neighbor], indent=2))
scripts = Path(__file__).resolve().parent
for script in ['audit_demo_trajectory_collisions.py','audit_demo_grasp_sequence.py']:
    subprocess.run([sys.executable,str(scripts/script),str(dst),'--frame-range',str(first),str(last)],check=True)
geometry = json.loads((dst/'dense_collision_audit.json').read_text())
grasp = json.loads((dst/'grasp_sequence_audit.json').read_text())
passed = geometry['geometry_pass'] and not grasp['gravity_failures'] and geometry['max_joint_step_deg'] <= 6
receipt = dict(candidate_only=True, frame_range=[first,last], boundary_pass=passed,
               geometry_pass=geometry['geometry_pass'], gravity_failures=grasp['gravity_failures'],
               disturbance_failures=grasp['disturbance_failures'], full_sequence=False,
               other_frames_unvalidated=True, preserved_archive=str(archive),
               archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
               repaired_pose_sha256=hashlib.sha256((src/'g1_motion.npz').read_bytes()).hexdigest(),
               limitation='Sampled collision/gravity check; no full-motion or dynamic certificate.')
(dst/'recovered_boundary_receipt.json').write_text(json.dumps(receipt, indent=2))
print('RECOVERED_BOUNDARY',json.dumps(receipt),flush=True)
if not passed:
    raise RuntimeError('Recovered boundary failed; no merge or continuation')
