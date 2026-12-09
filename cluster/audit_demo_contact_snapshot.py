"""Independently audit closed contact-fit frames from an immutable snapshot."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument('source', type=Path)
p.add_argument('progress', type=Path)
p.add_argument('sequence', type=Path)
p.add_argument('destination', type=Path)
p.add_argument('--frames', type=int, nargs='+', required=True)
p.add_argument('--repair-local-crossings', action='store_true')
a = p.parse_args()
src, progress, sequence, dst = [x.resolve() for x in (a.source, a.progress, a.sequence, a.destination)]
paths = [progress/'contact_parameters_progress.npz', progress/'contact_track_progress.json']
before = [(x.stat().st_size, x.stat().st_mtime_ns) for x in paths]
blobs = [x.read_bytes() for x in paths]
after = [(x.stat().st_size, x.stat().st_mtime_ns) for x in paths]
if before != after:
    raise RuntimeError('Progress changed during snapshot; retry after the current write')
if after[1][1] < after[0][1]:
    raise RuntimeError('Parameter write is newer than its completion receipt; wait for the receipt')
rows = {r['frame']: r for r in json.loads(blobs[1])['frames']}
for frame in a.frames:
    r = rows[frame]
    if (r['maximum_anchor_error_m'] > .002 or r['maximum_hand_object_penetration_m'] > 1e-8
            or r['maximum_static_scene_penetration_m'] > 1e-8 or max(r['digit_gaps_m']) > .003):
        raise ValueError(f'Frame {frame} did not pass the fit gates')
h = dict(np.load(io.BytesIO(blobs[0])))
seq = np.load(sequence)
dst.mkdir(parents=True, exist_ok=False)
for item in src.iterdir():
    if item.name != 'human_parameters.npz':
        (dst/item.name).symlink_to(item.resolve(), target_is_directory=item.is_dir())
(dst/'human_parameters.npz').write_bytes(blobs[0])
(dst/'snapshot_receipt.json').write_text(json.dumps(dict(
    source=str(src), progress=str(progress), sequence=str(sequence), frames=a.frames,
    progress_sha256={x.name: hashlib.sha256(b).hexdigest() for x, b in zip(paths, blobs)},
    scope='Discrete frame diagnostics only; full sequence and continuous-time audits still required'), indent=2))
torch.set_num_threads(1)
root = Path.home()/'kevin/GVHMR'
os.chdir(root)
sys.path.insert(0, str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
from demo_human_surface import load_surface
model = load_surface(SmplxLite().eval(), dst)
if not np.array_equal(seq['faces'], model.faces):
    raise ValueError('Surface topology mismatch')
scripts = Path(__file__).resolve().parent
audit_rows = []
for frame in a.frames:
    target = dst/f'frame{frame:04d}'
    target.mkdir()
    model.other_default_pose = torch.tensor(h['incam_other_pose'][frame:frame+1])
    with torch.no_grad():
        vertices = model(**{k: torch.tensor(h['incam_'+k][frame:frame+1])
                           for k in ['body_pose', 'betas', 'global_orient', 'transl']})[0].numpy()
    correction = target/'surface_corrective.npz'
    np.savez(correction, source_frame=frame, faces=model.faces,
             reference_vertices=vertices, offset=seq['offsets'][frame])
    if a.repair_local_crossings:
        # Keep the original correction and an independently auditable, bounded
        # repair in separate files. This never edits the running fit or source.
        try:
            subprocess.run([sys.executable,str(scripts/'repair_demo_local_crossings.py'),
                            str(correction),str(target/'local_repair')],check=True)
        except subprocess.CalledProcessError as error:
            # A bounded single-frame repair can fail without invalidating the
            # immutable inputs for later frames. Record it; never promote it.
            audit_rows.append(dict(frame=frame,passed=False,
                repair_failed=True,repair_exit_code=error.returncode,
                diagnostic=str(target/'local_repair/repair_failure.json'),
                independent_checks_complete=False))
            (dst/'independent_snapshot_audit.json').write_text(json.dumps(dict(
                complete=False,frames=audit_rows,
                scope='Discrete requested frames only; not continuous-time certification'),indent=2))
            print('CONTACT_FRAME_REPAIR_FAILED',frame,error.returncode,flush=True)
            continue
        correction=target/'local_repair/surface_corrective.npz'
    for script, args in [
        ('audit_demo_human_self.py', ['--surface-correction', str(correction)]),
        ('audit_demo_human_scene_mesh.py', ['--surface-correction', str(correction)]),
        ('audit_demo_human_grasp.py', [str(correction)]),
    ]:
        subprocess.run([sys.executable, str(scripts/script), str(dst), *args], check=True)
    self_report = json.loads((correction.parent/'human_self_intersection_audit.json').read_text())
    scene_report = json.loads((correction.parent/'human_scene_mesh_audit.json').read_text())
    contact_report = json.loads((correction.parent/'human_grasp_contact_audit.json').read_text())
    failed = bool(self_report['frames_with_intersections'] or scene_report['worst']
            or scene_report['triangle_box_interior_overlaps']
            or scene_report['triangle_cylinder_interior_overlaps']
            or not contact_report['contact_geometry_pass'])
    audit_rows.append(dict(frame=frame,passed=not failed,correction=str(correction),
        self_intersections=self_report['frames_with_intersections'],scene_worst=scene_report['worst'],
        triangle_boxes=scene_report['triangle_box_interior_overlaps'],triangle_cylinders=scene_report['triangle_cylinder_interior_overlaps'],
        contact_geometry_pass=contact_report['contact_geometry_pass']))
    (dst/'independent_snapshot_audit.json').write_text(json.dumps(dict(
        complete=False,frames=audit_rows,scope='Discrete requested frames only; not continuous-time certification'),indent=2))
    print('CONTACT_FRAME_AUDITED', frame, 'FAILED' if failed else 'PASSED', flush=True)
(dst/'independent_snapshot_audit.json').write_text(json.dumps(dict(
    complete=True,frames=audit_rows,scope='Discrete requested frames only; not continuous-time certification'),indent=2))
if any(not row['passed'] for row in audit_rows):
    raise RuntimeError('Independent audit failures recorded; all requested frames inspected, no promotion')
