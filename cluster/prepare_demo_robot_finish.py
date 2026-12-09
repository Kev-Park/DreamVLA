"""Isolate a background-robot intrinsic color interpretation candidate.

Treat authored RGB swatches as sRGB instead of linear values. This is a visual
hypothesis, not a claim about the original model's color-space specification.
Geometry, pose, camera, lighting and all other object materials are unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=False)
rows=[]
for clip in range(1,7):
    source=a.source/f'clip{clip:02d}/parametric_assemblies.json'
    assembly=json.loads(source.read_text())
    for link in assembly['background_robot']['render_cache']:
        link['intrinsic_finish']=dict(basecolor_srgb=link['rgba'][:3],roughness=.45,
            provenance='Candidate sRGB interpretation of authored swatch; no image projection')
    dst=a.destination/f'clip{clip:02d}';dst.mkdir()
    (dst/'parametric_assemblies.json').write_text(json.dumps(assembly,indent=2))
    rows.append(dict(clip=clip,input_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
(a.destination/'robot_finish_receipt.json').write_text(json.dumps(dict(
    candidate_only=True,rows=rows,geometry_camera_pose_unchanged=True,
    original_color_space_unknown=True),indent=2))
