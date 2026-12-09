"""Isolated height-varying parametric cloth candidate; no projected textures.

The broad displacement vanishes at top, floor and side boundaries. The surface
is a single-valued graph over the panel plane, not a cloth dynamics simulation.
Keep shared dimensionless shape parameters across all six camera views.
"""
import argparse
import hashlib
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('rooms',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
a.destination.mkdir(parents=True,exist_ok=False)
rows=[]
for clip in range(1,7):
    name=f'clip{clip:02d}';source=a.rooms/name/'room_planes.json'
    room=json.loads(source.read_text())
    for cloth in room['curtains']:
        height=cloth['corners'][2][2]
        cloth['drape']=dict(amplitude_m=.025*height,cycles=2.5,diagonal_shift=.7)
    dst=a.destination/name;dst.mkdir()
    (dst/'room_planes.json').write_text(json.dumps(room,indent=2))
    rows.append(dict(clip=clip,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
(a.destination/'drape_candidate_receipt.json').write_text(json.dumps(dict(
    candidate_only=True,inputs=rows,materials_camera_motion_unchanged=True,
    shape_parameters_shared=True,source_texture_projection=False,
    requires_render_comparison=True,physical_cloth_simulation=False),indent=2))
