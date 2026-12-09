"""Quantify camera-fit consequences before changing scene or motion assets."""
import argparse
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('calibrations',type=Path);p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
a.destination.mkdir(parents=True,exist_ok=False)
rows=[]
def project(world,camera,rotation,K):
    c=(world-camera)@rotation
    q=c@K.T
    return q[...,:2]/q[...,2:]
for f in sorted(a.calibrations.glob('clip*/calibration_diagnostic.json')):
    clip=f.parent.name;src=a.source/clip
    meta=json.loads((src/'retarget_receipt.json').read_text())
    h=np.load(src/'human_parameters.npz');obj=np.load(src/'object_motion.npz')
    joints=h['incam_joints_smpl24'][:15].astype(float)
    scale=meta['human_to_robot_scale'];R=np.array(meta['camera_to_robotworld_rotation']);C=np.array(meta['camera_position']);K=np.array(meta['camera_intrinsics'])
    world=joints@R.T*scale+C
    feet=world[:,[7,8,10,11],2]
    initial_pixels=project(world,C,R,K)
    obj_pixels=project(obj['position'][:15],C,R,K)
    for candidate in json.loads(f.read_text())['candidates']:
        rot=np.array(candidate['camera_to_robotworld_rotation']);cam=np.array(candidate['camera_position']);intr=np.array(candidate['camera_intrinsics'])
        transformed=joints@rot.T*scale+cam
        delta=transformed[:,[7,8,10,11],2]-feet
        human_pixels=project(transformed,cam,rot,intr)
        object_pixels=project(obj['position'][:15],cam,rot,intr)
        rows.append(dict(clip=clip,mode=candidate['mode'],frames_checked=len(joints),
            current_foot_joint_z_range_m=[float(feet.min()),float(feet.max())],
            candidate_foot_joint_z_range_m=[float(transformed[:,[7,8,10,11],2].min()),float(transformed[:,[7,8,10,11],2].max())],
            foot_joint_height_change_range_m=[float(delta.min()),float(delta.max())],
            human_projection_change_max_px=float(np.linalg.norm(human_pixels-initial_pixels,axis=-1).max()),
            unchanged_object_projection_change_max_px=float(np.linalg.norm(object_pixels-obj_pixels,axis=-1).max()),
            requires_joint_motion_and_scene_refit=bool(np.abs(delta).max()>.02 or np.linalg.norm(human_pixels-initial_pixels,axis=-1).max()>5 or np.linalg.norm(object_pixels-obj_pixels,axis=-1).max()>5)))
report=dict(scene_modified=False,motion_modified=False,candidates=rows,
    scope='First 15 frames; ankle/toe joint heights, not skin or collision-mesh distances. Human is transformed with candidate camera/world mapping; object track held fixed. This diagnoses consequences, not task success or full physical validity.')
(a.destination/'calibration_grounding_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
