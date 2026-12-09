"""Join a corrected grasp to the unchanged approach without a pose discontinuity.

Candidate only: this does not certify self, scene, or temporal clearance.
"""
import argparse, hashlib, json, os, shutil, sys
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation

p = argparse.ArgumentParser()
p.add_argument('original', type=Path)
p.add_argument('corrected', type=Path)
p.add_argument('destination', type=Path)
p.add_argument('--approach-poses', type=Path, help='Original articulation for an isolated approach-restoration candidate; roots and timing stay fixed')
a = p.parse_args()
src, fixed, dst = a.original.resolve(), a.corrected.resolve(), a.destination.resolve()
if (fixed/'contact_track_audit.json').exists():
    report = json.loads((fixed/'contact_track_audit.json').read_text())
else:
    # Merged contact tracks retain their fitting rows and source identity in
    # separate receipts. They remain candidates, not independent certificates.
    merge = json.loads((fixed/'merge_receipt.json').read_text())
    if Path(merge['source']).resolve() != src or hashlib.sha256((src/'human_parameters.npz').read_bytes()).hexdigest() != merge['source_sha256']:
        raise ValueError('Merged track source identity mismatch')
    rows = json.loads((fixed/'contact_track_progress.json').read_text())['frames']
    report = dict(source=str(src), frames=rows,
                  frame_range=[min(r['frame'] for r in rows), max(r['frame'] for r in rows)])
first, last = report['frame_range']
if sorted(row['frame'] for row in report['frames']) != list(range(first, last+1)):
    raise ValueError('Contact report is incomplete or has duplicate frames')
if Path(report['source']).resolve() != src:
    raise ValueError('Correction uses another source')
if any(row['maximum_hand_object_penetration_m'] > 1e-8 or
       row['maximum_anchor_error_m'] > .002 or max(row['digit_gaps_m']) > .003
       for row in report['frames']):
    raise ValueError('Contact fitting failed; do not propagate it')
original = dict(np.load(src/'human_parameters.npz'))
h = dict(np.load(fixed/'human_parameters.npz'))
approach_receipt = None
if a.approach_poses:
    pose_path = a.approach_poses.resolve()
    observed = np.load(pose_path)
    if not np.array_equal(observed['K_fullimg'], original['K_fullimg']):
        raise ValueError('Approach camera/frame identity mismatch')
    restored_fields = []
    for coordinate in ['incam', 'global']:
        for field in ['body_pose', 'other_pose']:
            key = coordinate+'_'+field
            if field == 'other_pose' and key not in observed:
                continue  # Original GVHMR exports may contain no hand articulation.
            if observed[key].shape != original[key].shape:
                raise ValueError('Approach articulation schema mismatch')
            original[key] = observed[key].copy()
            h[key][:first] = observed[key][:first]
            restored_fields.append(key)
    approach_receipt = dict(source=str(pose_path), sha256=hashlib.sha256(pose_path.read_bytes()).hexdigest(),
        restored_frames=[0, first-1], restored_fields=restored_fields, roots_and_timing_unchanged=True)
start = max(0, first-12)  # 0.4 seconds at the source's 30-Hz sampling.
if start == first:
    raise ValueError('No approach interval is available')
frames = np.arange(start, first)
t = (frames-start)/(first-start)
gain = t*t*(3-2*t)
for coordinate in ['incam', 'global']:
    for field in ['body_pose', 'other_pose']:
        key = coordinate+'_'+field
        delta = h[key][first]-original[key][first]
        h[key][frames] = original[key][frames]+gain[:, None]*delta
        if not np.array_equal(h[key][:start+1], original[key][:start+1]):
            raise ValueError('Changed motion before the transition')

dst.mkdir(parents=True, exist_ok=False)
for name in ['scene.xml', 'scene_parameters.json', 'retarget_receipt.json',
             'g1_motion.npz', 'object_motion.npz', 'hand_model.json',
             'manual_path_edits.json', 'human_surface_settings.json']:
    if (fixed/name).exists():
        shutil.copy2(fixed/name, dst/name)
for name in ['environment', 'human_surface_model.npz']:
    if (fixed/name).exists():
        (dst/name).symlink_to((fixed/name).resolve(), target_is_directory=(fixed/name).is_dir())
if (fixed/'assembled_surface_sequence.npz').exists():
    # Offsets are only an initialization for independent candidate audits.
    # Changed approach poses invalidate any prior clearance certificate.
    (dst/'assembled_surface_sequence.npz').symlink_to((fixed/'assembled_surface_sequence.npz').resolve())
torch.set_num_threads(1)
root = Path.home()/'kevin/GVHMR'
os.chdir(root)
sys.path.insert(0, str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLiteSmplN24
model = SmplxLiteSmplN24().float().eval()
for coordinate in ['incam', 'global']:
    parts = []
    for i in range(0, len(h[coordinate+'_body_pose']), 8):
        model.other_default_pose = torch.tensor(h[coordinate+'_other_pose'][i:i+8], dtype=torch.float32)
        with torch.no_grad():
            parts.append(model(**{key: torch.tensor(h[coordinate+'_'+key][i:i+8], dtype=torch.float32)
                                  for key in ['body_pose', 'betas', 'global_orient', 'transl']}).numpy())
    h[coordinate+'_joints_smpl24'] = np.concatenate(parts)
np.savez(dst/'human_parameters.npz', **h)
meta = json.loads((dst/'retarget_receipt.json').read_text())
motion = dict(np.load(dst/'g1_motion.npz'))
motion['target_joints_zup'] = h['incam_joints_smpl24']@np.array(meta['camera_to_robotworld_rotation']).T*meta['human_to_robot_scale']+meta['camera_position']
np.savez(dst/'g1_motion.npz', **motion)
angles = {}
for label, data in [('original', original), ('blended', h)]:
    pose = data['incam_body_pose'].reshape(len(h['incam_body_pose']), -1, 3)
    r = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(*pose.shape[:2], 3, 3)
    relative = r[1:]@r[:-1].swapaxes(-1, -2)
    step = np.linalg.norm(Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec(), axis=1).reshape(relative.shape[:2])
    angles[label] = float(np.degrees(step[start:first+1].max()))
(dst/'contact_transition.json').write_text(json.dumps(dict(
    original=str(src), corrected=str(fixed), unchanged_prefix_end=start,
    approach_articulation_restoration=approach_receipt,
    transition_frames=[start, first], held_frames_unchanged=[first, last],
    maximum_body_joint_step_degrees_in_transition=angles,
    candidate_only=True, self_scene_temporal_audits_required=True), indent=2))
print('CONTACT_ENTRY_CANDIDATE_COMPLETE', flush=True)
