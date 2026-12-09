"""Bake a bounded neutral surface repair into a parametric DQS template.

The historical filename is retained for existing callers. Simplification can
also create canonical thigh crossings; the same 1 mm limit, inverse skinning,
unchanged skeleton and independent neutral checks apply to every region.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from demo_human_surface import load_surface
from repair_demo_rest_surface import intersections

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('source', type=Path)
p.add_argument('destination', type=Path)
a = p.parse_args()
src = a.source.resolve()
dst = a.destination.resolve()
dst.mkdir(parents=True, exist_ok=False)
settings = json.loads((src / 'human_surface_settings.json').read_text())
assert settings['skinning'] == 'dual_quaternion' and not settings['pose_correctives']
torch.set_num_threads(1)
root = Path.home() / 'kevin/GVHMR'
os.chdir(root)
sys.path.insert(0, str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite, batch_rigid_transform_v2
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_quaternion, quaternion_to_matrix

model = load_surface(SmplxLite().eval(), src)
h = np.load(src / 'human_parameters.npz')
params = dict(body_pose=torch.zeros((1, 63)), global_orient=torch.zeros((1, 3)),
              transl=torch.zeros((1, 3)), betas=torch.tensor(h['incam_betas'][:1]))
other = model.other_default_pose.reshape(1, -1).clone()
with torch.no_grad():
    before = model(**params)[0]
    skeleton = model.get_skeleton(params['betas']).clone()
np.savez(dst / 'neutral_input.npz', reference_vertices=before.numpy(), offset=np.zeros_like(before),
         faces=model.faces, source_frame=0, pose_kind='neutral_default_hand_not_source_frame')
scripts = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(scripts / 'repair_demo_local_crossings.py'),
                str(dst / 'neutral_input.npz'), str(dst / 'local_repair')], check=True)
correction = np.load(dst / 'local_repair/surface_corrective.npz')
displacement = torch.tensor(correction['offset'], dtype=torch.float32)
labels = model.lbs_weights.argmax(1)
changed = displacement.norm(dim=-1) > 1e-10
changed_regions = sorted(set(labels[changed].tolist()))
assert displacement.norm(dim=-1).max() <= .001
with torch.no_grad():
    full = torch.cat([params['global_orient'], params['body_pose'], other], -1)
    rot = axis_angle_to_matrix(full.reshape(-1, 55, 3))
    transforms = batch_rigid_transform_v2(rot, skeleton, model.parents)[1]
    real = matrix_to_quaternion(transforms[..., :3, :3])
    sign = torch.where(torch.einsum('bvk,bjk->bvj', real[:, labels], real) < 0, -1., 1.)
    qr = torch.einsum('bvj,bjk->bvk', sign * model.lbs_weights[None], real)
    qr = qr / qr.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    rest_shift = torch.einsum('vi,vij->vj', displacement, quaternion_to_matrix(qr)[0])
    model.v_template = model.v_template + rest_shift
    after = model(**params)[0]
    torch.testing.assert_close(after - before, displacement, atol=1e-6, rtol=0)
    assert torch.equal(model.get_skeleton(params['betas']), skeleton)
    default_crossings = len(intersections(after.numpy(), model.faces))
    model.other_default_pose = torch.zeros_like(other)
    zero_crossings = len(intersections(model(**params)[0].numpy(), model.faces))
if default_crossings or zero_crossings:
    raise RuntimeError(f'Neutral variants not both clear: default={default_crossings}, zero={zero_crossings}')
data = dict(np.load(src / 'human_surface_model.npz'))
data['v_template'] = model.v_template.numpy()
np.savez(dst / 'human_surface_model.npz', **data)
subprocess.run([sys.executable, str(scripts / 'prepare_demo_surface_review.py'), str(src),
                str(dst / 'human_surface_model.npz'), str(dst / src.name),
                '--skinning', 'dual_quaternion'], check=True)
receipt = dict(candidate_only=True, source=str(src), maximum_rest_shift_m=float(rest_shift.norm(dim=-1).max()),
               changed_dominant_joint_regions=changed_regions,
               skeleton_unchanged=True, pose_parameters_unchanged=True,
               neutral_default_crossings=default_crossings, neutral_zero_crossings=zero_crossings,
               full_motion_validated=False, input_sha256={name: hashlib.sha256((src/name).read_bytes()).hexdigest()
                   for name in ['human_parameters.npz', 'human_surface_model.npz']})
(dst / 'neutral_template_receipt.json').write_text(json.dumps(receipt, indent=2))
print('NEUTRAL_TEMPLATE_COMPLETE', json.dumps(receipt), flush=True)
