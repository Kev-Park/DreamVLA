"""Fit a small idle-arm pose correction to an intersection-free surface target.

The source motion remains the prior. Only left collar/shoulder/elbow rotations
change; the same bounded offset is applied throughout the clip without phases.
Independent surface, temporal and image reviews remain required.
"""
import argparse,json,os,sys,shutil
from pathlib import Path
import numpy as np,torch
from demo_human_surface import load_surface
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('surface_progress',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame',type=int,default=0);p.add_argument('--start-frame',type=int);p.add_argument('--include-wrist',action='store_true');p.add_argument('--include-fingers',action='store_true',help='Fit the free left hand articulation too; never use for an established grasp without contact validation');p.add_argument('--compensate-body-clearance',action='store_true',help='Move the free hand opposite the failed solve\'s largest nearby body displacement');p.add_argument('--outward-clearance-m',type=float,default=0);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json','human_surface_settings.json']:
    if (src/name).exists():shutil.copy2(src/name,dst/name)
for name in ['environment','human_surface_model.npz']:
    (dst/name).symlink_to((src/name).resolve(),target_is_directory=(src/name).is_dir())
if (src.parent/'shared_scene.json').exists():shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite,SmplxLiteSmplN24
model=load_surface(SmplxLite().eval(),src);old=dict(np.load(src/'human_parameters.npz'))
if not 0<=a.frame<len(old['incam_body_pose']):raise ValueError('Source frame outside clip')
params={k:torch.tensor(old['incam_'+k][a.frame:a.frame+1]) for k in ['body_pose','betas','global_orient','transl']}
if 'incam_other_pose' in old:model.other_default_pose=torch.tensor(old['incam_other_pose'][a.frame:a.frame+1])
with torch.no_grad():original=model(**params)[0]
target=torch.tensor(np.load(a.surface_progress)['positions'],dtype=torch.float32);labels=model.lbs_weights.argmax(1);mask=torch.isin(labels,torch.tensor([13,16,18,20,*range(25,40)]));ids=torch.where(mask)[0]
body_compensation=None
if a.compensate_body_clearance:
 if a.outward_clearance_m:raise ValueError('Use one clearance target construction')
 hand=(labels==20)|torch.isin(labels,torch.arange(25,40))
 nearby=(original-original[hand].mean(0)).norm(dim=1)<.30
 eligible=(~mask)&nearby&(labels<25)
 displacement=target-original
 scores=displacement.norm(dim=1);scores[~eligible]=-1
 vertex=int(scores.argmax());shift=-displacement[vertex]
 if not .005<float(shift.norm())<=.10:raise ValueError('No bounded nearby body deformation to compensate')
 gain=torch.zeros(len(labels));gain[labels==18]=.5;gain[hand]=1
 target=target+gain[:,None]*shift[None]
 body_compensation=dict(body_vertex=vertex,body_joint=int(labels[vertex]),hand_translation_camera_m=shift.tolist(),magnitude_m=float(shift.norm()))
if a.outward_clearance_m:
 if not 0<a.outward_clearance_m<=.1:raise ValueError('Idle-hand displacement must be bounded to 10 cm')
 joints=old['incam_joints_smpl24'][a.frame];direction=joints[16]-joints[17];direction/=np.linalg.norm(direction)
 scale=json.loads((src/'retarget_receipt.json').read_text())['human_to_robot_scale']
 gain=torch.zeros(len(labels));gain[labels==18]=.5;gain[(labels==20)|torch.isin(labels,torch.tensor(list(range(25,40))))]=1
 target=original+gain[:,None]*torch.tensor(direction,dtype=torch.float32)[None]*(a.outward_clearance_m/scale)
distance=(target-original).norm(dim=1);weights=1+20*(distance[ids]>.005).float()
fit_joints=[13,16,18]+([20] if a.include_wrist else [])
indices=torch.tensor([3*(j-1)+axis for j in fit_joints for axis in range(3)]);delta=torch.zeros(len(indices),requires_grad=True)
finger_delta=torch.zeros(45,requires_grad=True);original_other=model.other_default_pose.detach().clone()
opt=torch.optim.Adam([delta]+([finger_delta] if a.include_fingers else []),lr=.008)
best=None
for iteration in range(250):
    opt.zero_grad();pose=params['body_pose'].clone();pose[:,indices]=pose[:,indices]+delta
    other=original_other.clone()
    if a.include_fingers:other[:,9:54]+=finger_delta
    model.other_default_pose=other
    prediction=model(**dict(params,body_pose=pose))[0]
    loss=(((prediction[ids]-target[ids])**2).sum(1)*weights).mean()+.0001*(delta**2).sum()
    if a.include_fingers:loss=loss+.00001*(finger_delta**2).sum()
    if best is None or loss.item()<best[0]:best=(loss.item(),delta.detach().clone(),finger_delta.detach().clone())
    loss.backward();opt.step()
    with torch.no_grad():delta.clamp_(-.35 if a.compensate_body_clearance else -.15,.35 if a.compensate_body_clearance else .15);finger_delta.clamp_(-.35,.35)
delta=best[1].numpy();before=old['incam_joints_smpl24'].copy()
gain=np.ones(len(before))
if a.start_frame is not None:
    if not 0<=a.start_frame<a.frame:raise ValueError('Correction onset must precede fitting frame')
    t=np.clip((np.arange(len(before))-a.start_frame)/(a.frame-a.start_frame),0,1);gain=t*t*(3-2*t)
old['incam_body_pose']=old['incam_body_pose'].copy();old['incam_body_pose'][:,indices.numpy()]+=gain[:,None]*delta
old['global_body_pose']=old['global_body_pose'].copy();old['global_body_pose'][:,indices.numpy()]+=gain[:,None]*delta
if a.include_fingers:
    for coordinate in ['incam','global']:
        old[coordinate+'_other_pose']=old[coordinate+'_other_pose'].copy()
        old[coordinate+'_other_pose'][:,9:54]+=gain[:,None]*best[2].numpy()
jmodel=SmplxLiteSmplN24().float().eval()
for coordinate in ['incam','global']:
    joints=[]
    for start in range(0,len(before),8):
        end=min(start+8,len(before))
        if coordinate+'_other_pose' in old:jmodel.other_default_pose=torch.tensor(old[coordinate+'_other_pose'][start:end],dtype=torch.float32)
        with torch.no_grad():joints.append(jmodel(**{k:torch.tensor(old[coordinate+'_'+k][start:end],dtype=torch.float32) for k in ['body_pose','betas','global_orient','transl']}).numpy())
    old[coordinate+'_joints_smpl24']=np.concatenate(joints)
np.savez(dst/'human_parameters.npz',**old);meta=json.loads((src/'retarget_receipt.json').read_text());motion=dict(np.load(src/'g1_motion.npz'));motion['target_joints_zup']=old['incam_joints_smpl24']@np.array(meta['camera_to_robotworld_rotation']).T*meta['human_to_robot_scale']+meta['camera_position'];np.savez(dst/'g1_motion.npz',**motion)
K=old['K_fullimg'];project=lambda j:(lambda x:x[...,:2]/x[...,2:])(np.einsum('fij,fkj->fki',K,j));pixel=np.linalg.norm(project(old['incam_joints_smpl24'])-project(before),axis=-1)
receipt=dict(candidate_only=True,source=str(src),joints=['left_collar','left_shoulder','left_elbow'],rotation_vector_offset_rad=delta.reshape(-1,3).tolist(),maximum_axis_change_deg=float(np.degrees(abs(delta).max())),mean_joint_pixel_change=float(pixel.mean()),maximum_joint_pixel_change=float(pixel.max()),same_offset_all_frames=True,robot_qpos_unchanged=True,full_collision_review_required=True)
receipt['fitting_frame']=a.frame
receipt['joints']=['left_collar','left_shoulder','left_elbow']+(['left_wrist'] if a.include_wrist else [])
receipt['same_offset_all_frames']=a.start_frame is None
receipt['smooth_correction_onset_frame']=a.start_frame
receipt['outward_clearance_target_m']=a.outward_clearance_m
receipt['left_fingers_refit']=a.include_fingers
receipt['left_finger_offset_rad']=best[2].reshape(-1,3).tolist() if a.include_fingers else None
receipt['body_clearance_compensation']=body_compensation
(dst/'idle_arm_correction.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)

