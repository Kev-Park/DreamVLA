"""Check parametric camera mount endpoints against their attached solids.

This does not certify structural strength or all assembly intersections.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import bpy  # Initializes Blender's bundled mathutils module in this runtime.
from mathutils import Vector
p=argparse.ArgumentParser(description=__doc__);p.add_argument('rooms',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
rows=[]
for clip in range(1,7):
    path=a.rooms/f'clip{clip:02d}/room_planes.json';room=json.loads(path.read_text())
    ceiling=next(x for x in room['enclosure']['parts'] if x['name']=='ceiling')
    yaw=ceiling.get('yaw',0.);co,si=np.cos(yaw),np.sin(yaw);ceiling_rotation=np.array([[co,-si,0],[si,co,0],[0,0,1]])
    for spec in room['tracking_cameras']:
        rotation=np.array(Vector(spec['axis']).to_track_quat('Z','Y').to_matrix())
        local=(np.array(spec['mount_start'])-spec['center'])@rotation
        housing_clearance=np.array([spec['width'],spec['height'],spec['depth']])/2-np.abs(local)
        local=(np.array(spec['mount_end'])-ceiling['center'])@ceiling_rotation
        ceiling_clearance=np.array(ceiling['dimensions'])/2-np.abs(local)
        length=float(np.linalg.norm(np.array(spec['mount_end'])-spec['mount_start']))
        valid=bool(np.min(housing_clearance)>=-1e-8 and np.min(ceiling_clearance)>=-1e-8 and length>0 and spec['mount_width']>0)
        rows.append(dict(clip=clip,camera=spec['name'],mount_start_inside_housing=bool(np.min(housing_clearance)>=-1e-8),mount_end_inside_ceiling=bool(np.min(ceiling_clearance)>=-1e-8),minimum_housing_clearance_m=float(np.min(housing_clearance)),minimum_ceiling_clearance_m=float(np.min(ceiling_clearance)),mount_length_m=length,passed=valid,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
a.destination.mkdir(parents=True,exist_ok=False)
(a.destination/'tracking_mount_audit.json').write_text(json.dumps(dict(complete=True,passed=all(x['passed'] for x in rows),rows=rows,scope='Mount centerline endpoints overlap assigned housing and ceiling; not structural or full-assembly collision certification'),indent=2))
print('TRACKING_MOUNT_AUDIT',all(x['passed'] for x in rows),json.dumps(rows),flush=True)
