"""Export complete GEM motions to Holosoma's documented SMPL-X joint input."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from gem.utils.smplx_utils import make_smplx

root=Path.home()/'kevin'
os.chdir(root/'motion_extractors/GEM')
study=root/'eval_videos/motion_extraction_20261217'
out=study/'holosoma_gem/inputs';out.mkdir(parents=True,exist_ok=True)
rotation=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
body=make_smplx('supermotion_smpl24')
shape=np.load(root/'GVHMR/inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz')
for clip in range(1,7):
 name=f'clip{clip:02d}'
 source=study/'gem_full'/name/'smpl_params.pt'
 audit=json.loads((source.parent/'numeric_validation.json').read_text());assert audit['passed']
 data=torch.load(source,map_location='cpu',weights_only=True)
 params=data['body_params_global']
 with torch.no_grad():
  joints=body(**params).numpy()
 assert joints.shape==(audit['frames'],24,3) and np.isfinite(joints).all()
 zup=joints[:,:22]@rotation.T
 betas=params['betas'].median(dim=0).values.numpy()
 neutral=shape['v_template']+np.einsum('vci,i->vc',shape['shapedirs'][:,:,:10],betas)
 height=float(np.ptp(neutral[:,1]));assert 1.3<height<2.3,height
 path=out/f'{name}.npz'
 assert not path.exists(),path
 np.savez(path,global_joint_positions=zup,height=height,fps=30.,time=np.arange(len(zup))/30.)
 zmin=float(zup[:,[10,11],2].min())
 offset=zmin-0.1 if zmin>=0.1 else zmin
 (out/f'{name}.receipt.json').write_text(json.dumps({
  'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
  'method':'GEM','frames':len(zup),'fps':30,'axis_rotation':rotation.tolist(),
  'human_height_m':height,'height_provenance':'SMPL-X neutral-pose vertex extent using median extracted shape coefficients',
  'holosoma_scale':1.32/height,'holosoma_floor_offset_before_scaling':offset,
  'smoothing_applied':False,'retargeting_task':'robot_only','scene_collision_constraints':False,
  'finger_retargeting':False},indent=2))
 print('PREPARED',name,len(zup),height,flush=True)
