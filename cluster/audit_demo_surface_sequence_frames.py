"""Audit selected immutable surface-sequence frames without assuming a grasp.

These are discrete geometry checks; contact semantics, continuous motion and
dynamics require separate validation. No source or viewer assets are changed.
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

p = argparse.ArgumentParser()
for name in ['source', 'sequence', 'destination']:
    p.add_argument(name, type=Path)
p.add_argument('--frames', type=int, nargs='+', required=True)
p.add_argument('--repair-local-crossings', action='store_true')
a = p.parse_args()
src, seq, dst = (x.resolve() for x in [a.source, a.sequence, a.destination])
paths = [src/'human_parameters.npz', seq, src/'scene.xml', src/'object_motion.npz', src/'retarget_receipt.json']
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
before = {str(f): sha(f) for f in paths}
h = np.load(paths[0]); z = np.load(seq)
if not np.array_equal(z['frames'], np.arange(len(z['frames']))):
    raise ValueError('Requires a contiguous sequence indexed from zero')
if len(set(a.frames)) != len(a.frames) or any(not 0 <= f < len(z['frames']) for f in a.frames):
    raise ValueError('Invalid selected frames')
dst.mkdir(parents=True, exist_ok=False)
torch.set_num_threads(1)
root = Path.home()/'kevin/GVHMR'
os.chdir(root); sys.path.insert(0, str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
from demo_human_surface import load_surface
model = load_surface(SmplxLite().eval(), src)
if not np.array_equal(model.faces, z['faces']):
    raise ValueError('Surface topology mismatch')
scripts = Path(__file__).resolve().parent
rows = []
for frame in a.frames:
    folder = dst/f'frame{frame:04d}'; folder.mkdir()
    model.other_default_pose = torch.tensor(h['incam_other_pose'][frame:frame+1])
    with torch.no_grad():
        vertices = model(**{k: torch.tensor(h['incam_'+k][frame:frame+1])
            for k in ['body_pose', 'betas', 'global_orient', 'transl']})[0].numpy()
    correction = folder/'surface_corrective.npz'
    np.savez(correction, source_frame=frame, faces=z['faces'], reference_vertices=vertices, offset=z['offsets'][frame])
    if a.repair_local_crossings:
        result = subprocess.run([sys.executable, str(scripts/'repair_demo_local_crossings.py'),
                                 str(correction), str(folder/'local_repair')])
        if result.returncode:
            rows.append(dict(frame=frame, repair_failed=True, repair_exit_code=result.returncode))
            (dst/'sequence_frame_audit.json').write_text(json.dumps(dict(
                complete=False, frames=rows, input_sha256=before,
                scope='Selected discrete geometry only; failed repairs are not accepted'), indent=2))
            continue
        correction = folder/'local_repair/surface_corrective.npz'
    for script in ['audit_demo_human_self.py', 'audit_demo_human_scene_mesh.py']:
        subprocess.run([sys.executable, str(scripts/script), str(src), '--surface-correction', str(correction)], check=True)
    sa = json.loads((correction.parent/'human_self_intersection_audit.json').read_text())
    sc = json.loads((correction.parent/'human_scene_mesh_audit.json').read_text())
    rows.append(dict(frame=frame, correction=str(correction), self_intersections=sa['frames_with_intersections'],
        scene_worst=sc['worst'], boxes=sc['triangle_box_interior_overlaps'], cylinders=sc['triangle_cylinder_interior_overlaps']))
    if before != {str(f): sha(f) for f in paths}:
        raise RuntimeError('Source changed during audit')
    (dst/'sequence_frame_audit.json').write_text(json.dumps(dict(
        complete=len(rows)==len(a.frames), frames=rows, input_sha256=before,
        scope='Selected discrete geometry only; no grasp or continuous-motion certificate'), indent=2))
    print('SEQUENCE_FRAME_AUDITED', frame, flush=True)
