"""Keep inferred curtain sheets behind the observed mobile stand.

Depth-plane proposals are uncertain. Preserve their orientation and dimensions,
but minimally translate any plane that occludes visible stand beams. Outputs
remain candidates: source-view contours must be reviewed after this correction.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument('assemblies', type=Path)
p.add_argument('rooms', type=Path)
p.add_argument('destination', type=Path)
a = p.parse_args()
a.destination.mkdir(parents=True, exist_ok=False)
reports = []
for clip in range(1, 7):
    name = f'clip{clip:02d}'
    source = a.rooms/name/'room_planes.json'
    room = json.loads(source.read_text())
    assembly = json.loads((a.assemblies/name/'parametric_assemblies.json').read_text())
    if room['source_sha256'] != assembly['source_sha256']:
        raise ValueError('Source mismatch')
    C = np.array(room['camera']['position'])
    R = np.array(room['camera']['camera_to_world_rotation'])
    K = np.array(room['camera']['intrinsics'])
    points = []
    for part in assembly['mobile_stand']['parts']:
        if part['shape'] == 'box_beam':
            points.extend(np.linspace(part['start'], part['end'], 41))
    points = np.array(points)
    camera_points = (points-C)@R
    pixels = camera_points@K.T
    pixels = pixels[:,:2]/pixels[:,2:]
    visible = ((camera_points[:,2]>0)&(pixels[:,0]>=0)&(pixels[:,0]<1220)
               &(pixels[:,1]>=0)&(pixels[:,1]<960))
    points = points[visible]
    if not len(points):
        raise ValueError('No in-frame stand samples')
    scale = assembly['table']['width']/1.525
    changes = []

    def crossings(corners):
        start, end = corners[:2]
        edge = end-start
        length = np.linalg.norm(edge)
        axis = edge/length
        normal = np.cross(axis, [0,0,1])
        rays = points-C
        denom = rays@normal
        t = np.divide((start-C)@normal, denom,
                      out=np.full(len(points),np.inf), where=abs(denom)>1e-10)
        hits = C+rays*t[:,None]
        along = (hits-start)@axis
        return ((t>0)&(t<1)&(along>=0)&(along<=length)
                &(hits[:,2]>=0)&(hits[:,2]<=corners[2,2]))

    for curtain in room['curtains']:
        original = np.array(curtain['corners'])
        before = int(crossings(original).sum())
        if not before:
            continue
        edge = original[1]-original[0]
        normal = np.cross(edge/np.linalg.norm(edge), [0,0,1])
        if (original[0]-C)@normal < 0:
            normal = -normal
        # Put the complete sheet beyond all known foreground beam samples.
        # This is a conservative depth-order constraint, not depth ground truth.
        shift = max(0., float(np.max((points-original[0])@normal))+.06*scale)
        revised = original+normal*shift
        if crossings(revised).any():
            raise ValueError('Occlusion constraint did not resolve intersections')
        curtain['corners'] = revised.tolist()
        curtain['depth_order_correction'] = dict(
            original_corners=original.tolist(), translation_m=(normal*shift).tolist(),
            distance_m=shift, occluded_stand_samples_before=before,
            occluded_stand_samples_after=0,
            provenance='Known visible mobile stand is foreground to curtain; minimal normal translation to separate sampled beams',
            limitation='May change projected curtain boundary; not a measured plane position')
        changes.append(dict(name=curtain['name'], **curtain['depth_order_correction']))
    room['depth_order_audit'] = dict(stand_samples=len(points), changes=changes,
        original_room_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        scope='Finite curtain sheets versus camera-to-stand beam-center samples only; not scene collision certification')
    target = a.destination/name
    target.mkdir()
    (target/'room_planes.json').write_text(json.dumps(room, indent=2))
    reports.append(dict(clip=clip, changes=changes))
    print('ROOM_DEPTH_ORDER', name, [(x['name'],x['distance_m']) for x in changes], flush=True)
(a.destination/'depth_order_summary.json').write_text(json.dumps(reports, indent=2))
