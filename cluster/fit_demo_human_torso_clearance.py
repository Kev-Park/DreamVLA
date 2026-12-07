"""Bounded skeletal torso correction with planted feet and grasp anchors.

Fit the failed collision-free skin target back into skeletal articulation;
do not enlarge the skin deformation allowance. Output remains a candidate
requiring independent contact, scene, self and temporal checks.
"""
import argparse,json,os,shutil,sys
from pathlib import Path
import numpy as np
import torch
from demo_human_surface import load_surface

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('progress',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame',type=int,required=True);p.add_argument('--start-frame',type=int,required=True);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();h=dict(np.load(src/'human_parameters.npz'))
assert 0<=a.start_frame<a.frame<len(h['incam_body_pose']) and not dst.exists()
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite,SmplxLiteSmplN24
model=load_surface(SmplxLite().eval(),src);f=a.frame
params={k:torch.tensor(h['incam_'+k][f:f+1]) for k in ['body_pose','betas','global_orient','transl']}
model.other_default_pose=torch.tensor(h['incam_other_pose'][f:f+1])
with torch.no_grad():base=model(**params)[0]
target=torch.tensor(np.load(a.progress)['positions'],dtype=base.dtype)
labels=model.lbs_weights.argmax(1);torso=torch.isin(labels,torch.tensor([0,3,6,9]))
anchor_groups=[torch.where(labels==j)[0] for j in [7,10,8,11,42,45,54]]
anchors=torch.stack([base[ids].mean(0) for ids in anchor_groups])
weights=1+50*((target-base).norm(dim=1)>.01).float()
# Root translation plus the existing 21 articulated body joints. Finger pose,
# body shape and root orientation are fixed; translation does not rotate limbs.
delta=torch.zeros_like(params['body_pose'],requires_grad=True)
shift=torch.zeros_like(params['transl'],requires_grad=True)
opt=torch.optim.Adam([delta,shift],lr=.001);best=None
for iteration in range(700):
    opt.zero_grad();v=model(**dict(params,body_pose=params['body_pose']+delta,transl=params['transl']+shift))[0]
    predicted=torch.stack([v[ids].mean(0) for ids in anchor_groups]);anchor_error=(predicted-anchors).norm(dim=1)
    torso_error=((v[torso]-target[torso])**2).sum(1)
    loss=(torso_error*weights[torso]).mean()+.5*torso_error.max()+100*((predicted-anchors)**2).sum(1).mean()+.0001*delta.square().sum()+.01*shift.square().sum()
    score=float(loss.detach())
    if best is None or score<best[0]:best=(score,delta.detach().clone(),shift.detach().clone())
    loss.backward();opt.step()
    with torch.no_grad():delta.clamp_(-.15,.15);shift.clamp_(-.02,.02)
with torch.no_grad():
    delta.copy_(best[1]);shift.copy_(best[2]);v=model(**dict(params,body_pose=params['body_pose']+delta,transl=params['transl']+shift))[0]
    anchor_error=torch.stack([(v[ids].mean(0)-anchor).norm() for ids,anchor in zip(anchor_groups,anchors)])
    remaining=(v-target).norm(dim=1)
report=dict(candidate_only=True,source=str(src),fitting_frame=f,onset_frame=a.start_frame,maximum_anchor_error_m=float(anchor_error.max()),anchor_errors_m=anchor_error.tolist(),anchor_labels=[7,10,8,11,42,45,54],maximum_target_distance_m=float(remaining.max()),maximum_torso_target_distance_m=float(remaining[torso].max()),maximum_axis_change_deg=float(delta.abs().max()*180/np.pi),root_shift_camera_m=shift[0].tolist(),finger_pose_and_robot_object_motion_unchanged=True,independent_audits_required=True)
dst.mkdir(parents=True,exist_ok=False);(dst/'torso_clearance_correction.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if float(anchor_error.max())>.002:raise RuntimeError('Torso candidate moved a preserved anchor by more than 2 mm')
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json','human_surface_settings.json']:
    if (src/name).exists():shutil.copy2(src/name,dst/name)
for name in ['environment','human_surface_model.npz']:(dst/name).symlink_to((src/name).resolve(),target_is_directory=(src/name).is_dir())
if (src.parent/'shared_scene.json').exists():shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
t=np.clip((np.arange(len(h['incam_body_pose']))-a.start_frame)/(f-a.start_frame),0,1);gain=(t*t*(3-2*t))[:,None]
# Camera/global translations differ by a rotation. Infer it from root matrices
# for each frame, rather than applying a camera-space shift in world axes.
from scipy.spatial.transform import Rotation
rot=Rotation.from_rotvec(h['global_global_orient']).as_matrix()@Rotation.from_rotvec(h['incam_global_orient']).as_matrix().transpose(0,2,1)
for coord in ['incam','global']:h[coord+'_body_pose']=(h[coord+'_body_pose']+gain*delta.detach().numpy()).astype(h[coord+'_body_pose'].dtype)
camera_shift=gain*shift.detach().numpy();h['incam_transl']=(h['incam_transl']+camera_shift).astype(h['incam_transl'].dtype);h['global_transl']=(h['global_transl']+np.einsum('fij,fj->fi',rot,camera_shift)).astype(h['global_transl'].dtype)
before=h['incam_joints_smpl24'].copy()
jmodel=SmplxLiteSmplN24().eval()
for coord in ['incam','global']:
    rows=[]
    for start in range(0,len(gain),8):
        end=min(start+8,len(gain));jmodel.other_default_pose=torch.tensor(h[coord+'_other_pose'][start:end],dtype=torch.float32)
        with torch.no_grad():rows.append(jmodel(**{k:torch.tensor(h[coord+'_'+k][start:end],dtype=torch.float32) for k in params}).numpy())
    h[coord+'_joints_smpl24']=np.concatenate(rows)
def project(joints):
    q=np.einsum('fij,fkj->fki',h['K_fullimg'],joints);return q[...,:2]/q[...,2:]
pixels=np.linalg.norm(project(h['incam_joints_smpl24'])-project(before),axis=-1)
report.update(maximum_joint_pixel_change=float(pixels.max()),mean_joint_pixel_change=float(pixels.mean()))
(dst/'torso_clearance_correction.json').write_text(json.dumps(report,indent=2))
np.savez(dst/'human_parameters.npz',**h);meta=json.loads((src/'retarget_receipt.json').read_text());motion=dict(np.load(src/'g1_motion.npz'));motion['target_joints_zup']=h['incam_joints_smpl24']@np.array(meta['camera_to_robotworld_rotation']).T*meta['human_to_robot_scale']+meta['camera_position'];np.savez(dst/'g1_motion.npz',**motion)
