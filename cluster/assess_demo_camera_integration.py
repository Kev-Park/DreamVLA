"""Quantify scene/motion calibration mismatch without changing either product."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('motions',type=Path);p.add_argument('assemblies',type=Path);p.add_argument('destination',type=Path);a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=False)
rows=[]
for clip in range(1,7):
    name=f'clip{clip:02d}';src=a.motions/name;meta=json.loads((src/'retarget_receipt.json').read_text());assembly=json.loads((a.assemblies/name/'parametric_assemblies.json').read_text());human=np.load(src/'human_parameters.npz')
    if hashlib.sha256((src/'source_start.png').read_bytes()).hexdigest()!=assembly['source_sha256']:raise ValueError('Scene and motion source image differ')
    oldK=np.array(meta['camera_intrinsics']);newK=np.array(assembly['camera']['intrinsics']);oldR=np.array(meta['camera_to_robotworld_rotation']);newR=np.array(assembly['camera']['camera_to_world_rotation']);oldC=np.array(meta['camera_position']);newC=np.array(assembly['camera']['position']);scale=meta['human_to_robot_scale']
    joints=human['incam_joints_smpl24'].astype(float)
    def project(K):
        q=joints@K.T;return q[...,:2]/q[...,2:]
    valid=np.isfinite(joints).all(-1)&(joints[...,2]>.01);oldpixels=project(oldK);newpixels=project(newK);drift=np.linalg.norm(newpixels-oldpixels,axis=-1)
    visible=valid&(oldpixels[...,0]>=0)&(oldpixels[...,0]<1220)&(oldpixels[...,1]>=0)&(oldpixels[...,1]<960)
    oldworld=joints@oldR.T*scale+oldC;newworld=joints@newR.T*scale+newC
    feet=[7,8,10,11]
    row=dict(clip=clip,frames=len(joints),focal_ratio=(newK.diagonal()[:2]/oldK.diagonal()[:2]).tolist(),visible_joint_samples=int(visible.sum()),
             rigid_camera_aligned_projection_drift_px=dict(median=float(np.median(drift[visible])),p95=float(np.quantile(drift[visible],.95)),maximum=float(drift[visible].max())),
             inherited_foot_joint_z_m=dict(minimum=float(oldworld[:,feet,2].min()),median=float(np.median(oldworld[:,feet,2]))),
             proposed_foot_joint_z_m=dict(minimum=float(newworld[:,feet,2].min()),median=float(np.median(newworld[:,feet,2]))),
             rigid_world_transform=dict(rotation=(newR@oldR.T).tolist(),translation=(newC-newR@oldR.T@oldC).tolist()),
             source_human_parameters_sha256=hashlib.sha256((src/'human_parameters.npz').read_bytes()).hexdigest())
    rows.append(row);print('CAMERA_INTEGRATION',json.dumps(row),flush=True)
report=dict(complete=True,clips=rows,motion_modified=False,scene_modified=False,limitations=['Saved SMPL24 joints are model estimates, not independent observed 2D ground truth','Foot joint heights are not skin-floor penetration measurements','Reported transform aligns camera coordinates only and does not preserve image projection when intrinsics differ','No anisotropic body deformation or motion promotion performed'])
(a.destination/'camera_integration_diagnostic.json').write_text(json.dumps(report,indent=2))
