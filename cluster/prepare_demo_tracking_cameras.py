"""Editable overhead cameras from source outlines and inferred ceiling mounts."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
for key in ['rooms','assemblies','destination']:p.add_argument(key,type=Path)
a=p.parse_args();room=json.loads((a.rooms/'clip01/room_planes.json').read_text());assembly=json.loads((a.assemblies/'clip01/parametric_assemblies.json').read_text())
scale=assembly['table']['width']/1.525;c=room['camera'];C=np.array(c['position']);R=np.array(c['camera_to_world_rotation']);K=np.array(c['intrinsics'])
specs=[]
for index,(pixel,width) in enumerate([([108.,11.],36.),([747.,0.],42.)]):
    ray=R@np.linalg.solve(K,[*pixel,1.]);height=room['enclosure']['height']-.28*scale
    # Keep the inferred body in front of the first enclosure surface.
    bounds=[]
    for part in room['enclosure']['parts']:
        if part['name'] not in ['rear_wall','front_wall','side_left','side_right','ceiling']:continue
        yaw=part.get('yaw',0);co,si=np.cos(yaw),np.sin(yaw);rot=np.array([[co,-si,0],[si,co,0],[0,0,1]])
        origin=(C-np.array(part['center']))@rot;direction=ray@rot;half=np.array(part['dimensions'])/2
        parallel=np.abs(direction)<1e-12
        if np.any(parallel&(np.abs(origin)>half)):continue
        safe=np.where(parallel,1.,direction);u=(-half-origin)/safe;v=(half-origin)/safe
        near=np.max(np.where(parallel,-np.inf,np.minimum(u,v)));far=np.min(np.where(parallel,np.inf,np.maximum(u,v)))
        if far>=max(0.,near) and near>0:bounds.append(float(near))
    if ray[2]<=0 or not bounds:raise ValueError('Camera outline has no plausible overhead enclosure intersection')
    distance=min((height-C[2])/ray[2],min(bounds)-.18*scale/np.linalg.norm(ray))
    center=C+distance*ray;size=width*distance/K[0,0]
    if distance<=0 or not .025*scale<size<.35*scale:raise ValueError('Implausible tracking camera size')
    axis=C-center;axis/=np.linalg.norm(axis)
    specs.append(dict(name=f'tracking_camera_{index}',center=(center/scale).tolist(),axis=axis.tolist(),width=size/scale,height=1.1*size/scale,depth=.65*size/scale,manual_outline_center_px=pixel,manual_width_px=width))
a.destination.mkdir(parents=True,exist_ok=False)
for clip in range(1,7):
    source=a.rooms/f'clip{clip:02d}/room_planes.json';r=json.loads(source.read_text());s=json.loads((a.assemblies/f'clip{clip:02d}/parametric_assemblies.json').read_text());scale=s['table']['width']/1.525
    r['tracking_cameras']=[]
    for spec in specs:
        x=dict(spec);x['center']=(np.array(spec['center'])*scale).tolist()
        for key in ['width','height','depth']:x[key]=spec[key]*scale
        x['mount_end']=[x['center'][0],x['center'][1],r['enclosure']['height']]
        x['mount_start']=[x['center'][0],x['center'][1],x['center'][2]+x['height']*.3]
        x['mount_width']=.012*scale
        x['housing_color_srgb']=[.30,.31,.35]
        x['ring_emission_linear']=[.08,.12,.45]
        x['ring_emission_strength']=1.
        x['appearance_provenance']='Source-visible gray camera casing and blue illuminated ring; approximate intrinsic reflectance/emission, not radiometrically calibrated'
        x['provenance']='Clip01 manual camera outline; depth, rear casing and ceiling stem inferred. Shared table-normalized geometry. Intrinsic materials, no image projection.'
        r['tracking_cameras'].append(x)
    dst=a.destination/f'clip{clip:02d}';dst.mkdir();(dst/'room_planes.json').write_text(json.dumps(r,indent=2))
    (dst/'tracking_camera_receipt.json').write_text(json.dumps(dict(candidate_only=True,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),geometry_and_hidden_mounts_inferred=True,assembly_validation_pending=True),indent=2))
print('TRACKING_CAMERA_CANDIDATES',json.dumps(specs),flush=True)
