"""Source-aligned suspended fixture inside the existing inferred room.

The image fixes the fixture endpoints, not depth. Fixture depth is bounded by
the existing enclosure. Shared table-normalized geometry applies to all clips.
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
depth_bounds=[]
for ray in rays:
    hits=[]
    for part in room['enclosure']['parts']:
        if part['name'] not in ['rear_wall','front_wall','side_left','side_right','ceiling']:continue
        angle=part.get('yaw',0.);co,si=np.cos(angle),np.sin(angle)
        rotation_box=np.array([[co,-si,0],[si,co,0],[0,0,1]])
        local=(origin-np.array(part['center']))@rotation_box;direction=ray@rotation_box
        half=np.array(part['dimensions'])/2;parallel=np.abs(direction)<1e-12
        if np.any(parallel & (np.abs(local)>half)):continue
        safe=np.where(parallel,1.,direction)
        u=(-half-local)/safe;v=(half-local)/safe
        near=float(np.max(np.where(parallel,-np.inf,np.minimum(u,v))))
        far=float(np.min(np.where(parallel,np.inf,np.maximum(u,v))))
        if far>=max(0.,near) and near>0:hits.append(near)
    if not hits or ray[2]<=0:raise ValueError('Fixture ray lacks a valid enclosure depth bound')
    depth_bounds.append(float(origin[2]+min(hits)*ray[2]-.18*scale))
height=min(height,*depth_bounds)
if height<=origin[2]+.2*scale:raise ValueError('No plausible suspended fixture clearance')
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
    h=env['height']
    parts=env['parts']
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
    room['observed_luminaire_candidate']=dict(source_clip=1,manually_annotated_endpoints_px=pixels.tolist(),
        depth_prior='Suspended below existing ceiling, before first enclosure intersection with clearance',shared_normalized_endpoints=points.tolist(),
        original_bounds_xy=old_bounds.tolist(),fixture_length_normalized_m=length,
        enclosure_and_floor_unchanged=True,ray_height_bounds=depth_bounds,
        limitations=['Monocular depth and suspension length are ambiguous','Fixture lighting requires rerendered comparison'])
    dst=a.destination/f'clip{i:02d}';dst.mkdir();(dst/'room_planes.json').write_text(json.dumps(room,indent=2))
    rows.append(dict(clip=i,room_sha256=hashlib.sha256((a.rooms/f'clip{i:02d}/room_planes.json').read_bytes()).hexdigest(),bounds_xy=env['bounds_xy']))
(a.destination/'luminaire_receipt.json').write_text(json.dumps(dict(candidate_only=True,rows=rows,motion_and_camera_unchanged=True),indent=2))
print('LUMINAIRE_CANDIDATE_COMPLETE',length,flush=True)
