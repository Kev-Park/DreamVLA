"""Bounded shared curtain-height candidate from detected source line segments.

Only clips 3 and 4 fit the height multiplier; other clips are independent
projection checks. Automatic line association is a proposal, not ground truth.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares


def project(points, camera):
    c = (points-np.asarray(camera['position'])) @ np.asarray(camera['camera_to_world_rotation'])
    if (c[:, 2] <= 0).any():
        raise ValueError('Rail behind camera')
    q = c @ np.asarray(camera['intrinsics']).T
    return q[:, :2]/q[:, 2:]/2


def rail(room, factor, yaw=0.):
    corners = np.asarray(room['curtains'][0]['corners'], float)
    ends = corners[[3, 2]].copy()
    center = ends[:, :2].mean(0)
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    ends[:, :2] = (ends[:, :2]-center) @ rotation.T + center
    ends[:, 2] *= factor
    return project(ends, room['camera'])


def distance(points, line):
    v = line[1]-line[0]
    return (points-line[0]) @ np.array([-v[1], v[0]])/np.linalg.norm(v)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('sources', 'rooms', 'destination'):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    cv2.setNumThreads(1)
    items = []
    for clip in range(1, 7):
        name = f'clip{clip:02d}'
        rp, sp = a.rooms/name/'room_planes.json', a.sources/name/'source_start.png'
        room = json.loads(rp.read_text())
        if hashlib.sha256(sp.read_bytes()).hexdigest() != room['source_sha256']:
            raise ValueError('Source image mismatch')
        image = cv2.imread(str(sp))
        assert image is not None
        image = cv2.resize(image, (610, 480), interpolation=cv2.INTER_AREA)
        line = rail(room, 1.)
        direction = line[1]-line[0]
        direction /= np.linalg.norm(direction)
        raw = cv2.createLineSegmentDetector().detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))[0]
        proposals = []
        for segment in ([] if raw is None else raw[:, 0].reshape(-1, 2, 2)):
            vector = segment[1]-segment[0]
            length = np.linalg.norm(vector)
            if length < 45 or abs(vector @ direction)/length < .995:
                continue
            offset = np.abs(distance(segment, line)).mean()
            along = ((segment.mean(0)-line[0]) @ direction)/np.linalg.norm(line[1]-line[0])
            if offset > 16 or not -.05 < along < 1.05:
                continue
            proposals.append(dict(endpoints=segment.tolist(), length_px=float(length),
                                  initial_distance_px=float(offset), score=float(length/(1+(offset/10)**2))))
        proposals.sort(key=lambda x: -x['score'])
        if not proposals:
            raise ValueError(f'No reliable long-line proposal for {name}; do not move geometry')
        items.append((room, image, proposals, rp, sp))
    # Fix the center/depth; fit only rail height and a bounded in-plane yaw.
    def residual(x):
        return np.concatenate([distance(np.asarray(items[i][2][0]['endpoints']), rail(items[i][0], x[0], x[1])) for i in (2, 3)])
    fit = least_squares(residual, [1., 0.], bounds=([.95, -.05], [1.05, .05]), loss='soft_l1', f_scale=2.)
    if not fit.success:
        raise ValueError(fit.message)
    factor, yaw = map(float, fit.x)
    a.destination.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, (original, image, proposals, rp, sp) in enumerate(items, 1):
        room = copy.deepcopy(original)
        curtain = room['curtains'][0]
        before = float(curtain['corners'][2][2])
        for j in (2, 3):
            curtain['corners'][j][2] *= factor
        curtain['support']['top_z'] *= factor
        corners = np.array(curtain['corners'])
        center = corners[:, :2].mean(0)
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        corners[:, :2] = (corners[:, :2]-center) @ rotation.T + center
        curtain['corners'] = corners.tolist()
        # Geometry stays editable; posts and cloth derive from these same ends.
        record = dict(clip=i, fitting_clip=i in (3, 4), factor=factor, yaw_radians=yaw,
                      old_height_m=before, new_height_m=before*factor,
                      detected_line=proposals[0], other_proposals=proposals[1:],
                      before_mean_distance_px=float(np.abs(distance(np.asarray(proposals[0]['endpoints']), rail(original, 1))).mean()),
                      after_mean_distance_px=float(np.abs(distance(np.asarray(proposals[0]['endpoints']), rail(original, factor, yaw))).mean()),
                      input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (rp, sp)})
        room['curtain_rail_candidate'] = dict(candidate_only=True, approved_geometry=False,
            height_multiplier=factor, yaw_radians=yaw, fit_clips=[3,4], method='Long source line proposal; robust shared height/yaw fit',
            contact_revalidation_required=True, provenance=record)
        target = a.destination/f'clip{i:02d}'
        target.mkdir()
        (target/'room_planes.json').write_text(json.dumps(room, indent=2))
        for points, color in ((np.asarray(proposals[0]['endpoints']), (255,255,0)), (rail(original, 1), (0,0,255)), (rail(original, factor, yaw), (0,255,0))):
            cv2.line(image, tuple(np.round(points[0]).astype(int)), tuple(np.round(points[1]).astype(int)), color, 1, cv2.LINE_AA)
        cv2.putText(image, 'cyan detected / red old / green candidate', (8,470), cv2.FONT_HERSHEY_SIMPLEX, .43, (255,255,255), 1)
        assert cv2.imwrite(str(target/'rail_proposal.png'), image)
        rows.append(record)
    report = dict(complete=True, candidate_only=True, height_multiplier=factor,
                  fit_clips=[3,4], independent_clips=[1,2,5,6], rows=rows,
                  limitations=['Line associations are automated proposals, not semantic annotations.',
                               'Only first curtain height/yaw changes; camera and all motions untouched.',
                               'Static intersections and motion clearance must be rechecked before integration.'])
    (a.destination/'rail_fit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
