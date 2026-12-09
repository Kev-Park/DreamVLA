"""Source-sized parametric winch candidate with an inferred mast bracket.

Approximate manual center/radius evidence comes from clip01. Depth and axle
orientation retain the existing prior. No robot, camera or motion is changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('assemblies',type=Path);p.add_argument('destination',type=Path)
a=p.parse_args()
first=json.loads((a.assemblies/'clip01/parametric_assemblies.json').read_text())
winch=next(x for x in first['mobile_stand']['parts'] if x['name']=='winch')
scale=first['table']['width']/1.525
camera=first['camera'];R=np.array(camera['camera_to_world_rotation']);C=np.array(camera['position']);K=np.array(camera['intrinsics'])
old_camera=(np.array(winch['center'])-C)@R
pixel=np.array([22.,140.]);radius_px=40.
center=(C+R@np.linalg.solve(K,[*pixel,1.])*old_camera[2])/scale
radius=radius_px*old_camera[2]/K[0,0]/scale
if not .05<radius<.25:raise ValueError('Unexpected winch category size')
a.destination.mkdir(parents=True,exist_ok=False);rows=[]
for clip in range(1,7):
    source=a.assemblies/f'clip{clip:02d}/parametric_assemblies.json';s=json.loads(source.read_text())
    scale=s['table']['width']/1.525;parts=s['mobile_stand']['parts']
    w=next(x for x in parts if x['name']=='winch');mast=next(x for x in parts if x['name']=='mast')
    previous=dict(w);w['center']=(center*scale).tolist();w['radius']=radius*scale
    w['color_srgb']=[.9,.48,.08];w['connected_to']='winch_mounting_bracket'
    axis=np.array(w['axis']);axis/=np.linalg.norm(axis)
    # Bracket ends at the axle behind the disk; intentional attachment overlap
    # is distinct from unrelated scene intersections and needs assembly audit.
    back=np.array(w['center'])-axis*w['depth']/2
    parts.append(dict(name='winch_mounting_bracket',shape='box_beam',start=mast['end'],end=back.tolist(),
        cross_section=[.03*scale,.045*scale],material='painted_dark_steel',connected_to='mast',
        provenance='Inferred attachment bracket; exact hidden mechanism unobserved'))
    w['provenance']='Approximate clip01 center/radius; shared table-normalized geometry; existing depth/axis prior'
    s['winch_refinement']=dict(candidate_only=True,reference_clip=1,manual_center_px=pixel.tolist(),manual_radius_px=radius_px,
        prior_camera_depth=float(old_camera[2]),previous=previous,
        limitations=['Center/radius manually estimated, not segmentation ground truth','Projection radius uses weak-perspective approximation',
                    'Hidden axle and bracket geometry inferred','No structural-load or full assembly collision certificate'],
        motion_camera_and_other_geometry_unchanged=True)
    dst=a.destination/f'clip{clip:02d}';dst.mkdir();(dst/'parametric_assemblies.json').write_text(json.dumps(s,indent=2))
    rows.append(dict(clip=clip,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
(a.destination/'winch_refinement_receipt.json').write_text(json.dumps(dict(candidate_only=True,rows=rows),indent=2))
print('WINCH_CANDIDATE_COMPLETE',center.tolist(),radius,flush=True)
