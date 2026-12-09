"""Test fixed motion intrinsics against visible scene anchors and foot heights.

Read-only calibration candidates, not promoted scene/motion changes. Inherited
foot heights and fitted table corners are diagnostic constraints, not truth.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

p=argparse.ArgumentParser()
for key in ['motions','assemblies','destination']:p.add_argument(key,type=Path)
a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=False);rows=[]
for clip in range(1,7):
    name=f'clip{clip:02d}';src=a.motions/name;m=json.loads((src/'retarget_receipt.json').read_text());assembly=json.loads((a.assemblies/name/'parametric_assemblies.json').read_text());cam=assembly['camera'];R0=np.array(cam['camera_to_world_rotation']);C0=np.array(cam['position']);K0=np.array(cam['intrinsics']);K=np.array(m['camera_intrinsics']);scale=m['human_to_robot_scale']
    joints=np.load(src/'human_parameters.npz')['incam_joints_smpl24'].astype(float);feet=joints[:,[7,8,10,11]].reshape(-1,3);oldR=np.array(m['camera_to_robotworld_rotation']);oldC=np.array(m['camera_position']);target_z=(feet@oldR.T*scale+oldC)[:,2]
    parts={p['name']:p for p in assembly['mobile_stand']['parts']};stand=np.array([parts[f'base_beam_{i}']['start'] for i in range(4)]+[parts['mast']['start'],parts['mast']['end']]);valid=np.array(assembly['mobile_stand']['valid_landmarks'],bool);stand_observed=np.array(assembly['mobile_stand']['observed_landmarks_px'])
    corners=np.array(assembly['table']['corners']);table_points=corners[:2]
    def project(points,R,C,intrinsics):
        q=(points-C)@R@intrinsics.T;return q[:,:2]/q[:,2:]
    table_observed=project(table_points,R0,C0,K0)
    points=np.vstack([table_points,stand[valid]]);observed=np.vstack([table_observed,stand_observed[valid]])
    for mode in ['scene_landmarks','scene_and_inherited_ground']:
        def unpack(v):return Rotation.from_rotvec(v[:3]).as_matrix()@R0,C0+v[3:]
        def residual(v):
            R,C=unpack(v);image=(project(points,R,C,K)-observed).ravel()
            ground=((feet@R.T*scale+C)[:,2]-target_z)
            # Normalize the long foot sequence so clip length doesn't change
            # the balance. One cm RMS has a ten-pixel residual norm.
            return np.r_[image,ground*1000/np.sqrt(len(ground)) if mode.endswith('ground') else [],v[:3]*2,v[3:]*2]
        result=least_squares(residual,np.zeros(6),bounds=([-0.3]*3+[-.8]*3,[.3]*3+[.8]*3),max_nfev=300)
        R,C=unpack(result.x);error=project(points,R,C,K)-observed;dz=(feet@R.T*scale+C)[:,2]-target_z
        row=dict(clip=clip,mode=mode,optimizer_success=bool(result.success),camera=dict(intrinsics=K.tolist(),camera_to_world_rotation=R.tolist(),position=C.tolist()),scene_landmark_rmse_px=float(np.sqrt(np.mean(error**2))),table_corner_rmse_px=float(np.sqrt(np.mean(error[:2]**2))),stand_landmark_rmse_px=float(np.sqrt(np.mean(error[2:]**2))),foot_joint_height_change_rms_m=float(np.sqrt(np.mean(dz**2))),foot_joint_height_change_max_m=float(abs(dz).max()),proposed_foot_joint_minimum_m=float(((feet@R.T*scale+C)[:,2]).min()),correction=result.x.tolist(),projected_landmarks_px=project(points,R,C,K).tolist(),target_landmarks_px=observed.tolist())
        rows.append(row);print('SHARED_CAMERA_DIAGNOSTIC',json.dumps(row),flush=True)
report=dict(complete=True,candidates=rows,scene_modified=False,motion_modified=False,limitations=['No camera or motion promoted','Two table landmarks inherit current depth-fit projections; stand targets are approximate image annotations','Inherited joint heights are not independently measured physical ground contacts','Remaining scene silhouette/texture and all motion contacts require validation after any calibration change'])
(a.destination/'shared_camera_diagnostic.json').write_text(json.dumps(report,indent=2))
