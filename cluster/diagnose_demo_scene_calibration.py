"""CPU-only camera/table sensitivity diagnostic; never modifies a scene or motion."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

p = argparse.ArgumentParser()
p.add_argument('source', type=Path)
p.add_argument('destination', type=Path)
p.add_argument('--table-evidence', type=Path)
p.add_argument('--background-evidence', type=Path)
a = p.parse_args()
src, dst = a.source.resolve(), a.destination.resolve()
dst.mkdir(parents=True, exist_ok=False)
meta = json.loads((src/'retarget_receipt.json').read_text())
table = json.loads((src/'table_outline_fit.json').read_text())
stand = json.loads((src/'semantic_assembly.json').read_text())
ann = json.loads(Path(__file__).with_name('demo_v12_annotations.json').read_text())
scene = json.loads((src/'scene_parameters.json').read_text())
spec = scene['table']
x0 = np.array([*spec['center_xy'],spec['yaw_radians'],spec['length']/2,spec['width']/2])
camera0 = np.array(meta['camera_position'])
rotation0 = np.array(meta['camera_to_robotworld_rotation'])
K0 = np.array(meta['camera_intrinsics'])
z = spec['height']+.001

def corners(x):
    xy = np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])*np.array([x[3],x[4],1])
    return xy@Rotation.from_euler('z',x[2]).as_matrix().T+[x[0],x[1],z]

def project(points, rotation=rotation0, camera=camera0, K=K0):
    c = (points-camera)@rotation
    q = c@K.T
    return q[:,:2]/q[:,2:]

t = ann['table']
if a.table_evidence:
    clip = int(src.name.removeprefix('clip'))
    evidence = next(row for row in json.loads(a.table_evidence.read_text())['clips'] if row['clip']==clip)
    import hashlib
    if evidence['source_sha256'] != hashlib.sha256((src/'source_start.png').read_bytes()).hexdigest():
        raise ValueError('Table evidence belongs to another source image')
    refined = evidence['border_refinement']
    if not refined['complete']:
        raise ValueError('Table border extraction did not complete')
    near_px,far_px,back_exit,front_exit = refined['polygon_px']
    t = dict(near_left=near_px,far_left=far_px,near_edge_exit=front_exit,
             far_edge_exit=back_exit,visible_polygon=refined['polygon_px'])
q0 = project(corners(x0))
near = np.argmin(np.linalg.norm(q0-t['near_left'],axis=1))
far = np.argmin(np.linalg.norm(q0-t['far_left'],axis=1))
assert (near-far)%4 in (1,3)
near_other = next(i for i in [(near-1)%4,(near+1)%4] if i != far)
far_other = next(i for i in [(far-1)%4,(far+1)%4] if i != near)

def line_distance(q, start, end):
    v = np.array(end)-start
    return np.dot(q-start,[-v[1],v[0]])/np.linalg.norm(v)

def table_residual(q):
    return np.r_[q[near]-t['near_left'],q[far]-t['far_left'],
                 line_distance(np.array(t['near_edge_exit']),q[near],q[near_other]),
                 line_distance(np.array(t['far_edge_exit']),q[far],q[far_other])]

# Pin the existing stand's projected landmarks as a cross-object stability check.
# They are not measured 3-D truth; source annotation residuals are reported too.
parts = {v['name']:v for v in stand['parts']}
landmarks = np.array([parts['base_rear']['start'],parts['base_left']['end'],
                      parts['base_front']['end'],parts['base_rear']['end'],
                      parts['mast']['start'],parts['mast']['end']])
stand_before = project(landmarks)
stand_observed = np.array(ann['mobile_stand']['base_corners']+
                          [ann['mobile_stand']['mast_foot'],ann['mobile_stand']['mast_center_at_height']])
stand_has_observation = src.name=='clip01'
stand_valid = np.ones(len(landmarks),dtype=bool)
if a.background_evidence:
    import hashlib
    background = json.loads(a.background_evidence.read_text())
    if background['source_images'][src.name] != hashlib.sha256((src/'source_start.png').read_bytes()).hexdigest():
        raise ValueError('Background evidence belongs to another image')
    if src.name != 'clip01':
        row = next(x for x in background['clips'] if x['clip']==int(src.name.removeprefix('clip')))
        stand_observed = np.array(row['transferred_stand_landmarks_px'])
        stand_valid = (np.array(row['nearby_inlier_counts'])>=3)&(np.array(row['nearest_inlier_distance_px'])<40)
    shape = cv2.imread(str(src/'source_start.png')).shape
    stand_valid &= (stand_observed[:,0]>=0)&(stand_observed[:,0]<shape[1])&(stand_observed[:,1]>=0)&(stand_observed[:,1]<shape[0])
    if stand_valid.sum()<3:
        raise ValueError('Insufficient locally supported stand landmarks')
    stand_has_observation = True
stand_target = stand_observed if a.background_evidence else stand_before
results = []
human = np.load(src/'human_parameters.npz')
foot_camera = human['incam_joints_smpl24'][:,[7,8,10,11],:].reshape(-1,3).astype(float)
human_scale = meta['human_to_robot_scale']
foot_reference_z = (foot_camera@rotation0.T*human_scale+camera0)[:,2]
for mode in ['rigid_table','camera_and_rigid_table','camera_and_shared_table','camera_shared_grounded']:
    # Dimensions and tabletop height remain fixed. Camera corrections are bounded.
    initial = np.zeros(10)
    bound = np.r_[[1.,1.,np.pi/3],[.12,.12,.12],[.25,.25,.25],.25]
    if mode == 'rigid_table':
        active = np.arange(3)
    elif mode == 'camera_shared_grounded':
        # Preserve human image projections exactly: fixed intrinsics. Derive
        # camera height from the existing mean ankle/toe world height.
        active = np.arange(8)
    else:
        active = np.arange(10)
    def unpack(values):
        v = initial.copy(); v[active] = values
        x = x0.copy();x[:3] += v[:3]
        if mode in ['camera_and_shared_table','camera_shared_grounded']:
            # Category-size hypothesis, not a recovered metric measurement.
            # Preserve the existing human/world conversion for this diagnostic.
            x[3:] = np.array([2.74,1.525])*.5*meta['human_to_robot_scale']
        rot = rotation0@Rotation.from_rotvec(v[3:6]).as_matrix()
        cam = camera0+v[6:9]
        if mode == 'camera_shared_grounded':
            cam[2] = np.mean(foot_reference_z-(foot_camera@rot.T*human_scale)[:,2])
            v[8] = cam[2]-camera0[2]
        K = K0.copy();K[0,0] *= np.exp(v[9]);K[1,1] *= np.exp(v[9])
        return v,x,rot,cam,K
    def residual(values):
        v,x,rot,cam,K = unpack(values)
        grounded = ((foot_camera@rot.T*human_scale+cam)[:,2]-foot_reference_z)*1000 if mode=='camera_shared_grounded' else np.array([])
        return np.r_[table_residual(project(corners(x),rot,cam,K)),
                     (project(landmarks,rot,cam,K)-stand_target)[stand_valid].ravel(),
                     v[:3]*[2,2,2],v[3:6]*30,v[6:9]*10,v[9]*10,grounded]
    fit = least_squares(residual,initial[active],bounds=(-bound[active],bound[active]),max_nfev=500)
    v,x,rot,cam,K = unpack(fit.x)
    projected = project(corners(x),rot,cam,K)
    sp = project(landmarks,rot,cam,K)
    row = dict(mode=mode,optimizer_success=bool(fit.success),table_parameters=x.tolist(),
               camera_position=cam.tolist(),camera_to_robotworld_rotation=rot.tolist(),camera_intrinsics=K.tolist(),
               table_residual_px=table_residual(projected).tolist(),
               table_component_rmse_px=float(np.sqrt(np.mean(table_residual(projected)**2))),
               stand_change_rmse_px=float(np.sqrt(np.mean((sp-stand_before)**2))),
               stand_annotation_rmse_px=float(np.sqrt(np.mean((sp-stand_observed)[stand_valid]**2))) if stand_has_observation else None,
               correction=v.tolist(),projected_table_corners=projected.tolist())
    if mode in ['camera_and_shared_table','camera_shared_grounded']:
        row['dimension_prior'] = dict(unscaled_length_m=2.74,unscaled_width_m=1.525,
            source='https://joola.com/blogs/blog/how-to-play-table-tennis-basic-rules',
            status='Regulation table category hypothesis; exact model/metric scale not independently measured')
    if mode == 'camera_shared_grounded':
        row['grounding_constraint'] = dict(intrinsics_unchanged=True,
            all_frame_foot_joint_height_change_max_m=float(np.abs((foot_camera@rot.T*human_scale+cam)[:,2]-foot_reference_z).max()),
            scope='Preserve inherited ankle/toe joint heights, not a replacement for skin and continuous collision audits')
    results.append(row)
    image = cv2.imread(str(src/'source_start.png'))
    for poly,color in [(q0,(255,0,255)),(projected,(0,255,255)),(np.array(t['visible_polygon']),(0,255,0))]:
        cv2.polylines(image,[np.clip(poly,-10000,10000).astype(np.int32)],True,color,2,cv2.LINE_AA)
    cv2.putText(image,'magenta: current | yellow: candidate | green: approximate annotation',(10,940),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
    cv2.imwrite(str(dst/(mode+'.png')),image)
report = dict(source=str(src),scene_modified=False,motion_modified=False,
              current_table_component_rmse_px=float(np.sqrt(np.mean(table_residual(q0)**2))),
              current_stand_annotation_rmse_px=float(np.sqrt(np.mean((stand_before-stand_observed)[stand_valid]**2))) if stand_has_observation else None,
              table_evidence=str(a.table_evidence) if a.table_evidence else 'clip01 manual annotations',
              background_evidence=str(a.background_evidence) if a.background_evidence else None,
              stand_landmark_indices_used=np.where(stand_valid)[0].tolist(),
              residual_definition='Visible corner coordinate differences plus observed image-edge exit distances to projected table edge lines; no off-screen endpoint weighting',
              candidates=results,limitations=['Single-view camera/shape ambiguity remains.',
              'Approximate image edge evidence only; no whole-scene fidelity or metric-scale certificate.',
              'Stand shift is relative to the existing reconstruction. Transferred image landmarks remain approximate and may contain parallax bias.',
              'Any adopted camera or table change requires all scene, human and robot projections/contact audits again.'])
(dst/'calibration_diagnostic.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
