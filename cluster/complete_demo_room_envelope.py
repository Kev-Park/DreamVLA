"""Editable room envelope and supported fixtures around observed assemblies.

Unobserved bounds are completion priors. They are never recorded as recovered
metric measurements. Source-backed curtain and foreground geometry are intact.
"""
import argparse
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('assemblies',type=Path);p.add_argument('rooms',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
a.destination.mkdir(parents=True,exist_ok=False)
for clip in range(1,7):
    name=f'clip{clip:02d}'
    assembly=json.loads((a.assemblies/name/'parametric_assemblies.json').read_text())
    room=json.loads((a.rooms/name/'room_planes.json').read_text())
    if assembly['source_sha256']!=room['source_sha256']:raise ValueError('Evidence mismatch')
    scale=assembly['table']['width']/1.525
    points=[*assembly['table']['corners'],room['camera']['position']]
    for curtain in room['curtains']:points.extend(curtain['corners'])
    for part in assembly['mobile_stand']['parts']:
        if 'start' in part:points.extend([part['start'],part['end']])
    points=np.array(points)
    lo=points[:,:2].min(0)-.65*scale;hi=points[:,:2].max(0)+.85*scale
    height=max(3.2*scale,float(points[:,2].max())+.45*scale)
    thickness=.10*scale;center=(lo+hi)/2;span=hi-lo
    parts=[]
    def add(name,center,size,color,parent,role):
        parts.append(dict(name=name,shape='box',center=list(center),dimensions=list(size),
            material=dict(basecolor_srgb=color,roughness=.85),connected_to=parent,provenance=role))
    for axis in (0,1):
        for side,bound in [('low',lo[axis]),('high',hi[axis])]:
            pos=[*center,height/2];pos[axis]=bound
            dims=[*span,height];dims[axis]=thickness
            add(f'wall_{axis}_{side}',pos,dims,[.70,.69,.62],'floor','Inferred enclosure beyond observed curtains')
    add('ceiling',[*center,height],[*span,thickness],[.73,.72,.66],'walls','Inferred height above observed equipment')
    # Supported overhead channels and luminaires are category priors consistent
    # with the visible lab ceiling; exact fixture layout is not calibrated.
    for index,fraction in enumerate((.25,.65)):
        y=lo[1]+span[1]*fraction
        add(f'ceiling_channel_{index}',[center[0],y,height-.09*scale],
            [span[0],.07*scale,.18*scale],[.45,.46,.43],'ceiling','Inferred structural channel spanning walls')
        add(f'light_mount_{index}',[center[0],y,height-.23*scale],
            [1.25*scale,.12*scale,.10*scale],[.55,.55,.52],f'ceiling_channel_{index}','Connected luminaire housing')
        add(f'light_diffuser_{index}',[center[0],y,height-.285*scale],
            [1.18*scale,.10*scale,.01*scale],[.95,.94,.86],f'light_mount_{index}','Inferred opaque diffuser; illumination calibration pending')
    room['enclosure']=dict(bounds_xy=[lo.tolist(),hi.tolist()],height=height,parts=parts,
        assumptions=['Room axis follows table axes; unseen wall depths are not measured',
            'Bounds contain observed assemblies plus clearance',
            'Ceiling fixtures have plausible supports but approximate count and layout'],
        candidate_only=True)
    # Ensure the ground supports every enclosure wall, including inferred areas.
    old=np.array(room['floor']['xy_bounds']);room['floor']['xy_bounds']=[np.minimum(old[0],lo-thickness).tolist(),np.maximum(old[1],hi+thickness).tolist()]
    target=a.destination/name;target.mkdir();(target/'room_planes.json').write_text(json.dumps(room,indent=2))
    print('ROOM_ENVELOPE',name,flush=True)
