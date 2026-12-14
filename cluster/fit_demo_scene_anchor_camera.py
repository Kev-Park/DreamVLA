"""Camera candidates fitted to measured table edges and approximate stand anchors.

No geometry, intrinsics or motions change. Held-out curtain lines diagnose
cross-object consistency; all candidates require motion/contact revalidation.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def project(points, camera):
    xyz = (points-np.array(camera['position'])) @ np.array(camera['camera_to_world_rotation'])
    if (xyz[:, 2] <= 0).any():
        raise ValueError('Anchor behind camera')
    q = xyz @ np.array(camera['intrinsics']).T
    return q[:, :2]/q[:, 2:]


def line_distance(points, line):
    v = line[1]-line[0]
    return (points-line[0]) @ np.array([-v[1], v[0]])/np.linalg.norm(v)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('assemblies', 'rooms', 'table_evidence', 'rail_evidence', 'sources', 'destination'):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    cv2.setNumThreads(1)
    table_report = json.loads(a.table_evidence.read_text())
    rail_report = json.loads(a.rail_evidence.read_text())
    a.destination.mkdir(parents=True, exist_ok=False)
    rows = []
    for i in range(1, 7):
        name = f'clip{i:02d}'
        ap, rp, sp = a.assemblies/name/'parametric_assemblies.json', a.rooms/name/'room_planes.json', a.sources/name/'source_start.png'
        assembly, room = [json.loads(p.read_text()) for p in (ap, rp)]
        camera0 = assembly['camera']
        assert camera0 == room['camera']
        evidence = next(v for v in table_report['clips'] if v['clip'] == i)
        assert evidence['source_sha256'] == hashlib.sha256(sp.read_bytes()).hexdigest()
        border = evidence['border_refinement']
        assert border['complete']
        near, far, back_exit, front_exit = np.array(border['polygon_px'])
        table = np.array(assembly['table']['corners'])
        q0 = project(table, camera0)
        ni, fi = [int(np.argmin(np.linalg.norm(q0-v, axis=1))) for v in (near, far)]
        assert (ni-fi) % 4 in (1, 3)
        no = next(v for v in ((ni-1)%4, (ni+1)%4) if v != fi)
        fo = next(v for v in ((fi-1)%4, (fi+1)%4) if v != ni)
        parts = {v['name']:v for v in assembly['mobile_stand']['parts']}
        stand = np.array([parts[f'base_beam_{j}']['start'] for j in range(4)]+[parts['mast']['start'], parts['mast']['end']])
        valid = np.array(assembly['mobile_stand']['valid_landmarks'], bool)
        observed = np.array(assembly['mobile_stand']['observed_landmarks_px'])
        assert valid.sum() >= 3
        def unpack(v):
            return dict(intrinsics=camera0['intrinsics'],
                        position=(np.array(camera0['position'])+v[3:]).tolist(),
                        camera_to_world_rotation=(Rotation.from_rotvec(v[:3]).as_matrix() @ np.array(camera0['camera_to_world_rotation'])).tolist())
        def residuals(camera):
            q = project(table, camera)
            tr = np.r_[q[ni]-near, q[fi]-far,
                       line_distance(front_exit, q[[ni,no]]), line_distance(back_exit, q[[fi,fo]])]
            sr = (project(stand, camera)-observed)[valid].ravel()
            return tr, sr
        def residual(v):
            tr, sr = residuals(unpack(v))
            return np.r_[tr, sr, v[:3]*20, v[3:]*5]
        fit = least_squares(residual, np.zeros(6), bounds=([-0.05]*3+[-.15]*3,[.05]*3+[.15]*3), loss='soft_l1', f_scale=3., max_nfev=300)
        assert fit.success
        camera = unpack(fit.x)
        old_tr, old_sr = residuals(camera0)
        new_tr, new_sr = residuals(camera)
        rail = np.array(room['curtains'][0]['corners'])[[3,2]]
        detected = np.array(next(v for v in rail_report['rows'] if v['clip']==i)['detected_line']['endpoints'])*2
        row = dict(clip=i, correction=fit.x.tolist(), camera=camera,
                   table_rmse_before_px=float(np.sqrt(np.mean(old_tr**2))), table_rmse_after_px=float(np.sqrt(np.mean(new_tr**2))),
                   stand_rmse_before_px=float(np.sqrt(np.mean(old_sr**2))), stand_rmse_after_px=float(np.sqrt(np.mean(new_sr**2))),
                   heldout_rail_before_px=float(abs(line_distance(detected, project(rail, camera0))).mean()),
                   heldout_rail_after_px=float(abs(line_distance(detected, project(rail, camera))).mean()),
                   intrinsics_unchanged=True, geometry_unchanged=True, motion_unchanged=True,
                   input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ap,rp,sp,a.table_evidence,a.rail_evidence)})
        for original, filename, kind in ((assembly,'parametric_assemblies.json','assemblies'),(room,'room_planes.json','rooms')):
            value = copy.deepcopy(original)
            value['camera'] = camera
            value['anchor_camera_candidate'] = dict(candidate_only=True, accepted=False, previous_camera=camera0,
                revalidation_required='All scene, human, robot image alignment and contacts', evidence=row)
            out = a.destination/kind/name
            out.mkdir(parents=True)
            (out/filename).write_text(json.dumps(value, indent=2))
        image = cv2.imread(str(sp))
        assert image is not None
        for q, color in ((q0,(0,0,255)),(project(table,camera),(0,255,0)),(np.array(border['polygon_px']),(255,255,0))):
            cv2.polylines(image,[np.clip(q,-10000,10000).astype(np.int32)],True,color,2,cv2.LINE_AA)
        cv2.putText(image,'cyan source border / red old / green candidate',(12,940),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1)
        assert cv2.imwrite(str(a.destination/f'{name}_camera.png'), image)
        rows.append(row)
        print('ANCHOR_CAMERA', i, row['table_rmse_before_px'],row['table_rmse_after_px'],row['heldout_rail_before_px'],row['heldout_rail_after_px'],flush=True)
    (a.destination/'camera_fit.json').write_text(json.dumps(dict(complete=True,accepted=False,rows=rows,
        limitations=['Table corners extrapolate image borders; stand anchors are approximate.',
                     'Curtain is excluded from fitting but automated line identity remains uncertain.',
                     'No source motion transformed or validated; diagnostic candidates only.']),indent=2))


if __name__ == '__main__':
    main()
