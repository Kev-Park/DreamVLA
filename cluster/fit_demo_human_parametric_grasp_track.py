"""Transfer an audited human grasp through an existing object track.

Uses the baked parametric hand corrective with fixed validated finger articulation.
Only a candidate: all modified skin poses and inter-frame paths require audits.
"""
import argparse,json,shutil,os,sys
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation
from demo_human_surface import load_surface
from demo_human_scene_clearance import scene_violation
from fit_demo_dreamcontrol_hands import belongs
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('sequence',type=Path);p.add_argument('template',type=Path);p.add_argument('correction',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame-range',type=int,nargs=2,required=True);p.add_argument('--resume-candidate',type=Path);a=p.parse_args()
src=a.source.resolve();out=a.destination.resolve();out.mkdir(parents=True,exist_ok=False)
shutil.copy2(__file__,out/'contact_fit_source.py')
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json','human_surface_settings.json']:
 if (src/name).exists():shutil.copy2(src/name,out/name)
for name in ['environment','human_surface_model.npz']:
 if (src/name).exists():(out/name).symlink_to((src/name).resolve(),target_is_directory=(src/name).is_dir())
if (src.parent/'shared_scene.json').exists():shutil.copy2(src.parent/'shared_scene.json',out.parent/'shared_scene.json')
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite,SmplxLiteSmplN24
device='cuda' if torch.cuda.is_available() else 'cpu';t=lambda x:torch.tensor(np.array(x),dtype=torch.float32,device=device)
model=load_surface(SmplxLite().to(device).eval(),src);h=dict(np.load(src/'human_parameters.npz'));original={k:v.copy() for k,v in h.items()};template=np.load(a.template/'human_parameters.npz');correction=np.load(a.correction);seq=np.load(a.sequence);f=int(correction['source_frame'])
meta=json.loads((src/'retarget_receipt.json').read_text());tm=json.loads((a.template/'retarget_receipt.json').read_text())
for k in ['camera_to_robotworld_rotation','human_to_robot_scale','camera_position']:
 if not np.array_equal(meta[k],tm[k]):raise ValueError('Template world transform differs')
if not np.array_equal(model.faces,correction['faces']) or not np.array_equal(model.faces,seq['faces']):raise ValueError('Surface topology mismatch')
R=t(meta['camera_to_robotworld_rotation']);scale=meta['human_to_robot_scale'];origin=t(meta['camera_position']);obj=np.load(src/'object_motion.npz');to=np.load(a.template/'object_motion.npz')
if not np.array_equal(obj['position'],to['position']) or not np.array_equal(obj['quaternion_wxyz'],to['quaternion_wxyz']):raise ValueError('Template has another object route')
model.other_default_pose=t(template['incam_other_pose'][f:f+1])
with torch.no_grad():v=model(**{k:t(template['incam_'+k][f:f+1]) for k in ['body_pose','betas','global_orient','transl']})[0]
if not np.allclose(v.cpu().numpy(),correction['reference_vertices'],atol=1e-6,rtol=0):raise ValueError('Template correction does not match pose')
rotations=Rotation.from_quat(obj['quaternion_wxyz'][:,[1,2,3,0]]).as_matrix();world=(v+t(correction['offset']))@R.T*scale+origin;local=(world-t(obj['position'][f]))@t(rotations[f])
labels=model.lbs_weights.argmax(1);groups=[torch.where(labels==j)[0] for j in [21,40,43,52,42,45,54]];anchors=torch.stack([local[ids].mean(0) for ids in groups]);hand_ids=torch.where((labels==21)|(labels>=40))[0]
digit_groups=[torch.where(labels[hand_ids]==j)[0] for j in [42,45,54]]
image_groups=[torch.where(labels==j)[0] for j in [17,19,21]]
indices=torch.tensor([3*(j-1)+k for j in [14,17,19,21] for k in range(3)],device=device);finger_indices=torch.arange(54,99,device=device)
# Vessel and cap dimensions come directly from the unchanged scene.
import mujoco
m=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object');geoms=[g for g in range(m.ngeom) if m.geom_bodyid[g]==oid and m.geom_contype[g]]
if any(m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_CYLINDER for g in geoms):raise ValueError('This contact track requires cylindrical vessel/cap geometry')
colliders=[(t(m.geom_pos[g]),t(Rotation.from_quat(m.geom_quat[g,[1,2,3,0]]).as_matrix()),float(m.geom_size[g,0]),float(m.geom_size[g,1])) for g in geoms]
sd=mujoco.MjData(m);mujoco.mj_kinematics(m,sd);pelvis=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'pelvis')
arm_mask=torch.isin(labels,torch.tensor([14,17,19,21,*range(40,55)],device=device));arm_ids=torch.where(arm_mask)[0]
faces=torch.tensor(np.asarray(model.faces,dtype=np.int64),device=device);arm_faces=faces[arm_mask[faces].any(-1)]
scene_boxes=[(t(sd.geom_xpos[g]),t(sd.geom_xmat[g].reshape(3,3)),t(m.geom_size[g])) for g in range(m.ngeom) if m.geom_contype[g] and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX and not belongs(m,int(m.geom_bodyid[g]),pelvis) and not belongs(m,int(m.geom_bodyid[g]),oid)]
first,last=a.frame_range
if not 0<=first<=f<=last<len(h['incam_body_pose']):raise ValueError('Invalid contact span')
rows=[];previous=None
reused={}
if a.resume_candidate:
 report=json.loads((a.resume_candidate/'contact_track_progress.json').read_text())
 prior=np.load(a.resume_candidate/'contact_parameters_progress.npz')
 for name in ['object_motion.npz','retarget_receipt.json']:
  if (a.resume_candidate/name).read_bytes()!=(src/name).read_bytes():raise ValueError('Resume candidate has a different scene transform/object route')
 candidates={row['frame']:row for row in report['frames']}
 for direction in [range(f,last+1),range(f-1,first-1,-1)]:
  for frame in direction:
   row=candidates.get(frame)
   if row is None or row['maximum_anchor_error_m']>.002 or row['maximum_hand_object_penetration_m']>1e-8 or row.get('maximum_static_scene_penetration_m',float('inf'))>1e-8 or max(row['digit_gaps_m'])>.003:break
   for coordinate in ['incam','global']:
    for field in ['body_pose','other_pose']:h[coordinate+'_'+field][frame]=prior[coordinate+'_'+field][frame]
   reused[frame]=row;rows.append(row)
 (out/'resume_receipt.json').write_text(json.dumps(dict(source=str(a.resume_candidate),reused_frames=sorted(reused),candidate_only=True),indent=2))
# Grow outwards from the independently audited grasp. Starting before contact
# can trap the fingers on the opposite side of the vessel's collision barrier.
# Continue actual articulation, not an offset relative to a changing source pose.
blocks=[]
block_size=1 if a.resume_candidate else 4
for direction_frames in [np.arange(f,last+1),np.arange(f-1,first-1,-1)]:
 seed=t(template['incam_body_pose'][f,indices.cpu().numpy()])
 while len(direction_frames) and int(direction_frames[0]) in reused:
  seed=t(h['incam_body_pose'][direction_frames[0],indices.cpu().numpy()]);direction_frames=direction_frames[1:]
 for start in range(0,len(direction_frames),block_size):
  blocks.append((direction_frames[start:start+block_size],seed if start==0 else None))
for frames,seed in blocks:
 if seed is not None:previous=seed
 params={k:t(original['incam_'+k][frames]) for k in ['body_pose','betas','global_orient','transl']};other=t(original['incam_other_pose'][frames]);model.other_default_pose=other
 with torch.no_grad():original_vertices=model(**params);image_reference=torch.stack([original_vertices[:,ids].mean(1) for ids in image_groups],dim=1)
 image_reference=image_reference[...,:2]/image_reference[...,2:].clamp_min(.1)
 other[:,finger_indices]=t(template['incam_other_pose'][f,finger_indices.cpu().numpy()]);model.other_default_pose=other
 offset=t(seq['offsets'][frames]);orot=t(rotations[frames]);opos=t(obj['position'][frames]);delta=torch.zeros((len(frames),12),device=device,requires_grad=True)
 with torch.no_grad():
  # The recovered wrist rotates sharply near the grasp. Initialize from the
  # actual template articulation, not one additive offset shared by all poses.
  delta[:]=previous[None]-params['body_pose'][:,indices]
  delta[:,:3].clamp_(-.6,.6);delta[:,3:6].clamp_(-.7,.7);delta[:,6:9].clamp_(-1.,1.);delta[:,9:].clamp_(-1.5,1.5)
 optim=torch.optim.Adam([delta],lr=.003);best=None
 def evaluate():
  pose=params['body_pose'].clone();pose[:,indices]+=delta;vertices=model(**dict(params,body_pose=pose));w=(vertices+offset)@R.T*scale+origin;l=torch.bmm(w-opos[:,None],orot)
  distances=[]
  for c,r,rad,height in colliders:
   q=(l[:,hand_ids]-c)@r;q=torch.stack([q[...,:2].norm(dim=-1)-rad,q[...,2].abs()-height],dim=-1);distances.append(q.clamp_min(0).norm(dim=-1)+q.amax(-1).clamp_max(0))
  sdf=torch.stack(distances).amin(0);pred=torch.stack([l[:,ids].mean(1) for ids in groups],dim=1);image_points=torch.stack([vertices[:,ids].mean(1) for ids in image_groups],dim=1);image_points=image_points[...,:2]/image_points[...,2:].clamp_min(.1)
  scene_checks=[scene_violation(vertices[k],offset[k],R,scale,origin,arm_ids,arm_faces,scene_boxes) for k in range(len(frames))]
  return pose,pred,sdf,image_points,torch.cat([v[0] for v in scene_checks]),torch.stack([v[1] for v in scene_checks])
 # A source-root jump can put the propagated hand through the vessel before
 # fitting starts. Solve the bounded anchor geometry first, then apply the
 # unchanged image, scene, contact and smoothness objective and acceptance gates.
 # This is initialization only; it cannot qualify an output as collision-free.
 from scipy.optimize import least_squares
 initial_delta=delta.detach().clone()
 def seed_residual(flat):
  with torch.no_grad():
   trial=t(flat.reshape(len(frames),12));pose=params['body_pose'].clone();pose[:,indices]+=trial
   vertices=model(**dict(params,body_pose=pose));w=(vertices+offset)@R.T*scale+origin;l=torch.bmm(w-opos[:,None],orot)
   pred=torch.stack([l[:,ids].mean(1) for ids in groups],dim=1)
   return ((pred-anchors)*1000).cpu().numpy().astype(np.float64).ravel()
 bounds=np.tile(np.repeat([.6,.7,1.,1.5],3),len(frames))
 seed_start=np.clip(initial_delta.cpu().numpy().ravel().astype(np.float64),-bounds,bounds)
 seed_result=least_squares(seed_residual,seed_start,bounds=(-bounds,bounds),diff_step=.001,max_nfev=80)
 if np.linalg.norm(seed_result.fun)<np.linalg.norm(seed_residual(initial_delta.cpu().numpy().ravel())):
  with torch.no_grad():delta.copy_(t(seed_result.x.reshape(len(frames),12)))
 print('CONTACT_GEOMETRIC_SEED',dict(first=int(frames[0]),last=int(frames[-1]),evaluations=int(seed_result.nfev),anchor_residual_norm_mm=float(np.linalg.norm(seed_result.fun))),flush=True)
 for step in range(1800):
  if step==500:
   with torch.no_grad():delta.copy_(best[1])
   optim=torch.optim.Adam([delta],lr=.0005)
  optim.zero_grad();pose,pred,sdf,image_points,scene_gap,scene_depth=evaluate();violation=(.0002-sdf).clamp_min(0)
  articulation=pose[:,indices]
  smooth=(articulation[1:]-articulation[:-1]).square().mean() if len(frames)>1 else delta.sum()*0
  smooth=smooth+(articulation[0]-previous).square().mean()
  patches=torch.stack([sdf[:,ids].abs().topk(min(6,len(ids)),largest=False).values.mean(-1) for ids in digit_groups],dim=-1)
  loss=(pred-anchors).square().sum(-1).mean()*100000+100*(image_points-image_reference).square().sum(-1).mean()+1000*(patches-.0002).square().mean()+1e6*(violation.square().mean()+violation.square().amax(-1).mean())+1e8*(scene_gap.square().mean()+scene_gap.square().max())+.002*delta.square().mean()+.01*smooth
  if best is None or float(loss.detach())<best[0]:best=(float(loss.detach()),delta.detach().clone())
  if step%100==0:print('CONTACT_ITERATION',dict(first=int(frames[0]),last=int(frames[-1]),step=step,loss=float(loss.detach()),maximum_anchor_error_m=float((pred-anchors).norm(dim=-1).max().detach()),maximum_static_scene_penetration_m=float(scene_depth.max().detach())),flush=True)
  loss.backward();optim.step()
  with torch.no_grad():delta[:,:3].clamp_(-.6,.6);delta[:,3:6].clamp_(-.7,.7);delta[:,6:9].clamp_(-1.,1.);delta[:,9:].clamp_(-1.5,1.5)
 with torch.no_grad():delta.copy_(best[1]);pose,pred,sdf,image_points,scene_gap,scene_depth=evaluate();changes=delta.cpu().numpy();previous=pose[-1,indices].detach().clone();errors=(pred-anchors).norm(dim=-1).amax(-1).cpu().numpy();penetration=(-sdf).clamp_min(0).amax(-1).cpu().numpy();digit_gaps=torch.stack([sdf[:,ids].abs().amin(-1) for ids in digit_groups],dim=-1).cpu().numpy();image_delta=(image_points-image_reference).cpu().numpy();image_errors=np.linalg.norm(np.einsum('bij,bkj->bki',original['K_fullimg'][frames,:2,:2],image_delta),axis=-1).max(-1);scene_depths=scene_depth.cpu().numpy()
 for coordinate in ['incam','global']:
  h[coordinate+'_body_pose'][np.ix_(frames,indices.cpu().numpy())]+=changes
  h[coordinate+'_other_pose'][np.ix_(frames,finger_indices.cpu().numpy())]+=other[:,finger_indices].cpu().numpy()-original['incam_other_pose'][np.ix_(frames,finger_indices.cpu().numpy())]
 for frame,error,depth,gaps,pixel,scene_depth in zip(frames,errors,penetration,digit_gaps,image_errors,scene_depths):rows.append(dict(frame=int(frame),maximum_anchor_error_m=float(error),maximum_hand_object_penetration_m=float(depth),maximum_static_scene_penetration_m=float(scene_depth),digit_gaps_m=gaps.tolist(),maximum_arm_anchor_pixel_change=float(pixel)))
 np.savez(out/'contact_parameters_progress.npz',**h)
 (out/'contact_track_progress.json').write_text(json.dumps(dict(candidate_only=True,frames=rows,self_scene_temporal_audits_required=True),indent=2));print('CONTACT_BLOCK',dict(first=int(frames[0]),last=int(frames[-1]),maximum_anchor_error_m=float(errors.max()),maximum_hand_object_penetration_m=float(penetration.max())),flush=True)
 if errors.max()>.002 or penetration.max()>1e-8 or scene_depths.max()>1e-8 or digit_gaps.max()>.003:raise RuntimeError('Contact/clearance block rejected; candidate saved and propagation stopped')
jmodel=SmplxLiteSmplN24().to(device).eval()
for coordinate in ['incam','global']:
 jmodel.other_default_pose=t(h[coordinate+'_other_pose'])
 with torch.no_grad():h[coordinate+'_joints_smpl24']=jmodel(**{k:t(h[coordinate+'_'+k]) for k in ['body_pose','betas','global_orient','transl']}).cpu().numpy()
np.savez(out/'human_parameters.npz',**h);motion=dict(np.load(src/'g1_motion.npz'));motion['target_joints_zup']=h['incam_joints_smpl24']@np.array(meta['camera_to_robotworld_rotation']).T*scale+np.array(meta['camera_position']);np.savez(out/'g1_motion.npz',**motion)
(out/'contact_track_audit.json').write_text(json.dumps(dict(candidate_only=True,source=str(src),template=str(a.template),correction=str(a.correction),frame_range=[first,last],frames=rows,object_and_robot_motion_unchanged=True,self_scene_temporal_audits_required=True),indent=2));print('CONTACT_TRACK_CANDIDATE_COMPLETE',flush=True)
