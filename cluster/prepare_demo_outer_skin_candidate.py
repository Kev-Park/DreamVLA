"""Run the existing outer-skin recipe and independent audits in isolation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('source', type=Path)
p.add_argument('destination', type=Path)
a = p.parse_args()
src = a.source.resolve()
dst = a.destination.resolve()
dst.mkdir(parents=True, exist_ok=False)
scripts = Path(__file__).resolve().parent

def run(script, *args):
    command = [sys.executable, str(scripts / script), *map(str, args)]
    result = subprocess.run(command)
    if result.returncode:
        raise RuntimeError(f'{script} failed with exit {result.returncode}')

receipt = dict(source=str(src), candidate_only=True, automatically_promoted=False,
               input_sha256={name: hashlib.sha256((src / name).read_bytes()).hexdigest()
                             for name in ['human_parameters.npz', 'scene.xml', 'retarget_receipt.json']},
               recipe='Existing 4mm canonical outer skin, 88% reduction, transferred rig, dual quaternion skinning',
               limitation='No source pose changes; independent audits do not establish grasp, dynamics or video semantics.')
(dst / 'provenance.json').write_text(json.dumps(receipt, indent=2))
run('build_demo_outer_skin.py', src, dst / 'canonical')
run('build_demo_outer_skin.py', src, dst / 'reduced', '--surface', dst / 'canonical/human_surface_model.npz')
surface = json.loads((dst / 'reduced/outer_skin_audit.json').read_text())
if surface['canonical_intersections']:
    raise RuntimeError('Reduced canonical surface contains intersections; no posed candidate created')
run('prepare_demo_surface_review.py', src, dst / 'reduced/human_surface_model.npz', dst / src.name,
    '--skinning', 'dual_quaternion')
run('audit_demo_human_self.py', dst / src.name, '--neutral')
run('audit_demo_human_self.py', dst / src.name)
run('audit_demo_human_scene_mesh.py', dst / src.name)
reports = {name: json.loads((dst / src.name / name).read_text()) for name in
           ['human_neutral_self_audit.json', 'human_self_intersection_audit.json', 'human_scene_mesh_audit.json']}
summary = dict(candidate_only=True, audits_complete=True,
               neutral_intersecting_frames=reports['human_neutral_self_audit.json']['frames_with_intersections'],
               posed_intersecting_frames=reports['human_self_intersection_audit.json']['frames_with_intersections'],
               scene_worst=reports['human_scene_mesh_audit.json']['worst'],
               box_crossings=reports['human_scene_mesh_audit.json']['triangle_box_interior_overlaps'],
               cylinder_crossings=reports['human_scene_mesh_audit.json']['triangle_cylinder_interior_overlaps'])
(dst / 'candidate_audit_summary.json').write_text(json.dumps(summary, indent=2))
print('OUTER_SKIN_AUDITS_COMPLETE', json.dumps(summary), flush=True)
