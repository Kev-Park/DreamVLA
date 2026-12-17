"""Save source-camera registration and human skeletons for retargeting review."""
import json,os
from pathlib import Path
import numpy as np
import torch
from gem.utils.smplx_utils import make_smplx
root=Path.home()/'kevin';study=root/'eval_videos/motion_extraction_20261217'
os.chdir(root/'motion_extractors/GEM');body=make_smplx('supermotion_smpl24')
for i in range(1,7):
 name=f'clip{i:02d}';params=torch.load(study/f'gem_full/{name}/smpl_params.pt',map_location='cpu',weights_only=True)
 with torch.no_grad():
  camera=body(**params['body_params_incam']).numpy();world=body(**params['body_params_global']).numpy()
 a=camera[0];b=world[0];u,s,vt=np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0)))
 r=vt.T@u.T
 if np.linalg.det(r)<0:vt[-1]*=-1;r=vt.T@u.T
 c=b.mean(0)-r@a.mean(0)
 err=float(np.max(np.linalg.norm(a@r.T+c-b,axis=1)))
 assert err<1e-3,err
 out=study/f'holosoma_gem/review/{name}';out.mkdir(parents=True,exist_ok=True)
 np.savez(out/'view_inputs.npz',camera_joints=camera,global_joints=world,
          K=params['K_fullimg'].numpy(),camera_to_global_rotation=r,camera_global_position=c)
 (out/'camera_registration.json').write_text(json.dumps({'first_frame_max_rigid_fit_error_m':err,
    'registration':'Rigid alignment of paired GEM camera/global body joints; no motion correction'},indent=2))
 print('VIEW_INPUTS',name,err,flush=True)
