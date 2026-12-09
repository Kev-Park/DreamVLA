"""Source-aligned fixture and explicit inferred room-depth candidate.

The image fixes the fixture endpoints, not depth. Ceiling height is retained as
the existing prior. Shared table-normalized geometry is applied to all clips.
No camera, foreground assembly, curtain, or motion parameter is changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('rooms', type=Path)
p.add_argument('assemblies', type=Path)
p.add_argument('destination', type=Path)
a = p.parse_args()
rooms = [json.loads((a.rooms/f'clip{i:02d}/room_planes.json').read_text()) for i in range(1,7)]
assemblies = [json.loads((a.assemblies/f'clip{i:02d}/parametric_assemblies.json').read_text()) for i in range(1,7)]
room, assembly = rooms[0], assemblies[0]
scale = assembly['table']['width']/1.525
camera = room['camera']
rotation, origin = np.array(camera['camera_to_world_rotation']), np.array(camera['position'])
pixels = np.array([[42.,65.],[220.,85.]])
rays = np.linalg.solve(np.array(camera['intrinsics']), np.column_stack([pixels,np.ones(2)]).T).T @ rotation.T
height = room['enclosure']['height']-.25*scale
distance = (height-origin[2])/rays[:,2]
if np.any(distance <= 0):
    raise ValueError('Fixture rays do not reach the inferred ceiling in front of camera')
points = (origin+distance[:,None]*rays)/scale
length = float(np.linalg.norm(points[1]-points[0]))
if not .3 < length < 2.5:
    raise ValueError('Fixture length inconsistent with the selected category prior')
center = points.mean(0)
yaw = float(np.arctan2(*(points[1]-points[0])[:2][::-1]))
a.destination.mkdir(parents=True,exist_ok=False)
rows=[]
for i,(room,assembly) in enumerate(zip(rooms,assemblies),1):
    if room['source_sha256'] != assembly['source_sha256'] or room['camera'] != assembly['camera']:
        raise ValueError('Mismatched scene evidence')
    scale=assembly['table']['width']/1.525
    env=room['enclosure']; old_bounds=np.array(env['bounds_xy'])
    lo=np.minimum(old_bounds[0]/scale,points[:,:2].min(0)-.4)*scale
    hi=np.maximum(old_bounds[1]/scale,points[:,:2].max(0)+.4)*scale
    midpoint=(lo+hi)/2; span=hi-lo; h=env['height']
    parts=env['parts']
    for part in parts:
        name=part['name']; thickness=part['dimensions'][2] if name=='ceiling' else min(part['dimensions'][:2])
        if name in ['rear_wall','front_wall']:
            part.update(center=[float(midpoint[0]),float(hi[1] if name=='rear_wall' else lo[1]),h/2],dimensions=[float(span[0]),thickness,h],yaw=0.)
        elif name in ['side_left','side_right']:
            part.update(center=[float(lo[0] if name=='side_left' else hi[0]),float(midpoint[1]),h/2],dimensions=[float(span[1]),thickness,h],yaw=float(np.pi/2))
        elif name=='ceiling':
            part.update(center=[*map(float,midpoint),h],dimensions=[*map(float,span),thickness])
    def add(name,position,dimensions,color,parent,angle=0.):
        parts.append(dict(name=name,shape='box',center=list(map(float,position)),dimensions=list(map(float,dimensions)),yaw=angle,
            material=dict(basecolor_srgb=color,roughness=.75),connected_to=parent,
            provenance='Source fixture endpoint rays at inferred ceiling depth; hidden support dimensions are category priors'))
    c=center*scale
    add('observed_light_housing',c+[0,0,.025*scale],[(length+.04)*scale,.09*scale,.05*scale],[.6,.6,.57],'observed_light_support_0',yaw)
    add('light_diffuser_observed',c, [length*scale,.06*scale,.008*scale],[.96,.96,.9],'observed_light_housing',yaw)
    # This observed diffuser already emits through its material. Avoid adding
    # an uncalibrated area-light proxy on top of the existing room light rig.
    parts[-1]['emitter_power_w']=0.
    parts[-1]['lighting_provenance']='Emissive diffuser only; no additional area-light proxy power'
    for j,point in enumerate(points):
        z=point[2]*scale+.05*scale
        if z>=h:raise ValueError('Fixture support does not fit below ceiling')
        add(f'observed_light_support_{j}',[point[0]*scale,point[1]*scale,(z+h)/2],[.008*scale,.008*scale,h-z],[.35,.35,.33],'ceiling')
    env['bounds_xy']=[lo.tolist(),hi.tolist()]
    # The inferred enclosure extension needs a continuous supporting floor.
    floor_bounds=np.array(room['floor']['xy_bounds'])
    room['floor']['xy_bounds']=[np.minimum(floor_bounds[0],lo).tolist(),np.maximum(floor_bounds[1],hi).tolist()]
    room['observed_luminaire_candidate']=dict(source_clip=1,manually_annotated_endpoints_px=pixels.tolist(),
        depth_prior='Existing ceiling height minus0.25table-normalized meters',shared_normalized_endpoints=points.tolist(),
        original_bounds_xy=old_bounds.tolist(),fixture_length_normalized_m=length,
        limitations=['Monocular depth is ambiguous','Enclosure extension is inferred, not measured','Fixture lighting requires rerendered comparison'])
    dst=a.destination/f'clip{i:02d}';dst.mkdir();(dst/'room_planes.json').write_text(json.dumps(room,indent=2))
    rows.append(dict(clip=i,room_sha256=hashlib.sha256((a.rooms/f'clip{i:02d}/room_planes.json').read_bytes()).hexdigest(),bounds_xy=env['bounds_xy']))
(a.destination/'luminaire_receipt.json').write_text(json.dumps(dict(candidate_only=True,rows=rows,motion_and_camera_unchanged=True),indent=2))
print('LUMINAIRE_CANDIDATE_COMPLETE',length,flush=True)
