"""Editable diagonal cloth ridges inferred from clip01's visible draping.

This is a geometry candidate, not a physical cloth simulation or measured hidden
surface. Top/bottom support positions, material, cameras and motions stay fixed.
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
    source=a.source/f'clip{clip:02d}/room_planes.json'
    room=json.loads(source.read_text())
    for curtain in room['curtains']:
        height=curtain['corners'][2][2]
        curtain['fold_amplitude_m']*=.25
        drape=curtain['drape'];drape['amplitude_m']*=.5
        drape['ridges']=[dict(top_u=t,bottom_u=b,width_u=w,amplitude_m=h*height)
            for t,b,w,h in [(0.06,.38,.032,.038),(.57,.45,.045,-.032),(.93,.66,.035,.04)]]
        drape['provenance']='Approximate visible diagonal fold directions; hidden depth inferred; not cloth simulation'
    dst=a.destination/f'clip{clip:02d}';dst.mkdir()
    (dst/'room_planes.json').write_text(json.dumps(room,indent=2))
    rows.append(dict(clip=clip,input_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
(a.destination/'drape_candidate_receipt.json').write_text(json.dumps(dict(
    candidate_only=True,rows=rows,material_camera_support_unchanged=True,
    assembly_intersections_unverified=True,full_motion_integration=False),indent=2))
