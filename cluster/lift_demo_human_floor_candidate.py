"""Diagnostic constant floor lift, preserving every pose and timestamp."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('source', type=Path)
p.add_argument('destination', type=Path)
p.add_argument('--clip', type=int, required=True)
a = p.parse_args()
src = a.source.resolve()
report = json.loads((src / 'human_scene_mesh_audit.json').read_text())
allowed = {'v6_floor_slab', 'collision_floor'}
assert report['full_source_sequence_checked']
for key in ['worst', 'triangle_box_interior_overlaps', 'triangle_cylinder_interior_overlaps']:
    assert set(report[key]) <= allowed, 'Candidate requires floor-only scene intersections'
for name, digest in report['input_sha256'].items():
    assert hashlib.sha256((src / name).read_bytes()).hexdigest() == digest
torch.set_num_threads(1)
root = Path.home() / 'kevin/GVHMR'
os.chdir(root)
sys.path.insert(0, str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
from demo_human_surface import load_surface
model = load_surface(SmplxLite().eval(), src)
h = dict(np.load(src / 'human_parameters.npz'))
meta = json.loads((src / 'retarget_receipt.json').read_text())
R = np.array(meta['camera_to_robotworld_rotation'])
scale = meta['human_to_robot_scale']
C = np.array(meta['camera_position'])
m = mujoco.MjModel.from_xml_path(str(src / 'scene.xml'))
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
tops = []
for name in allowed:
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert i >= 0
    assert np.allclose(d.geom_xmat[i].reshape(3, 3)[:, 2], [0, 0, 1], atol=1e-6)
    tops.append(float(d.geom_xpos[i, 2] + (m.geom_size[i, 2] if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX else 0)))
minimum = float('inf')
with torch.no_grad():
    for f in range(len(h['incam_body_pose'])):
        if 'incam_other_pose' in h:
            model.other_default_pose = torch.tensor(h['incam_other_pose'][f:f+1])
        skin = model(**{k: torch.tensor(h['incam_' + k][f:f+1]) for k in
                       ['body_pose', 'betas', 'global_orient', 'transl']})[0].numpy()
        minimum = min(minimum, float((skin @ R.T * scale + C)[:, 2].min()))
lift = max(0., max(tops) + .0002 - minimum)
assert 0 < lift < .05, 'Requires separate review of larger geometry discrepancy'
delta = np.array([0, 0, lift]) @ R / scale
world_rotation = Rotation.from_rotvec(h['global_global_orient']).as_matrix() @ Rotation.from_rotvec(h['incam_global_orient']).as_matrix().transpose(0, 2, 1)
global_delta = np.einsum('fij,j->fi', world_rotation, delta)
for key, shift in [('incam_transl', delta), ('global_transl', global_delta),
                   ('incam_joints_smpl24', delta), ('global_joints_smpl24', global_delta[:, None])]:
    h[key] = (h[key] + shift).astype(h[key].dtype)
a.destination.mkdir(parents=True, exist_ok=False)
for item in src.iterdir():
    if item.name in ['image_audit', 'human_parameters.npz', 'retarget_receipt.json'] or 'audit' in item.name or 'progress' in item.name:
        continue
    (a.destination / item.name).symlink_to(item.resolve(), target_is_directory=item.is_dir())
np.savez(a.destination / 'human_parameters.npz', **h)
meta.update(method='Diagnostic constant whole-human floor lift; articulation and timing unchanged')
(a.destination / 'retarget_receipt.json').write_text(json.dumps(meta, indent=2))
(a.destination / 'floor_lift_receipt.json').write_text(json.dumps(dict(
    source=str(src), lift_m=lift, minimum_skin_height_before_m=minimum, floor_top_m=max(tops),
    candidate_only=True, pose_and_timing_unchanged=True, robot_object_unchanged_context_only=True,
    input_sha256=report['input_sha256'], limitation='No new grasp, retargeting, self-collision, or dynamics validation.'), indent=2))
scripts = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(scripts / 'audit_demo_pose_image_alignment.py'), str(a.destination),
                str(a.destination / 'image_audit'), '--clip', str(a.clip)], check=True)
subprocess.run([sys.executable, str(scripts / 'audit_demo_human_scene_mesh.py'), str(a.destination)], check=True)
