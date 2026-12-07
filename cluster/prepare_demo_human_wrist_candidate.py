"""Bound extreme recovered wrist rotations in an isolated anatomical candidate.

This is a motion change requiring source-video and collision review. It never
replaces a published result. No task phase or object attachment is introduced.
"""
import argparse,json,shutil,os,sys
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json','human_surface_settings.json']:
 if (src/name).exists():shutil.copy2(src/name,dst/name)
for name in ['environment','human_surface_model.npz']:
 if (src/name).exists():(dst/name).symlink_to((src/name).resolve(),target_is_directory=(src/name).is_dir())
if (src.parent/'shared_scene.json').exists():shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
h=dict(np.load(src/'human_parameters.npz'));before=h['incam_joints_smpl24'].copy();changes=[]
# Principal rotations avoid treating equivalent axis-angle wraps differently.
# A conservative 60-degree cone removes the observed near-reversed palms;
# its suitability for each task remains a visual-validation requirement.
for coordinate in ['incam','global']:
 pose=h[coordinate+'_body_pose'].copy().reshape(len(before),-1,3)
 for joint in [20,21]:
  rotation=Rotation.from_rotvec(pose[:,joint-1]).as_rotvec();angle=np.linalg.norm(rotation,axis=1)
  corrected=rotation*np.minimum(1,np.deg2rad(60)/np.maximum(angle,1e-12))[:,None]
  pose[:,joint-1]=corrected
  if coordinate=='incam':changes.append(dict(joint=joint,frames_changed=int((angle>np.deg2rad(60)).sum()),maximum_original_deg=float(np.degrees(angle.max()))))
 h[coordinate+'_body_pose']=pose.reshape(h[coordinate+'_body_pose'].shape)
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLiteSmplN24
model=SmplxLiteSmplN24().float().eval()
for coordinate in ['incam','global']:
 rows=[]
 for i in range(0,len(before),8):
  if coordinate+'_other_pose' in h:model.other_default_pose=torch.tensor(h[coordinate+'_other_pose'][i:i+8],dtype=torch.float32)
  with torch.no_grad():rows.append(model(**{k:torch.tensor(h[coordinate+'_'+k][i:i+8],dtype=torch.float32) for k in ['body_pose','betas','global_orient','transl']}).numpy())
 h[coordinate+'_joints_smpl24']=np.concatenate(rows)
np.savez(dst/'human_parameters.npz',**h)
meta=json.loads((src/'retarget_receipt.json').read_text());motion=dict(np.load(src/'g1_motion.npz'));motion['target_joints_zup']=h['incam_joints_smpl24']@np.array(meta['camera_to_robotworld_rotation']).T*meta['human_to_robot_scale']+meta['camera_position'];np.savez(dst/'g1_motion.npz',**motion)
report=dict(source=str(src),candidate_only=True,changes=changes,robot_qpos_unchanged=True,full_collision_and_source_video_review_required=True)
(dst/'wrist_candidate.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
