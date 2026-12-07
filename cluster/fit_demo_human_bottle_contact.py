"""Isolated articulated human bottle-grasp pilot; never promotes a trajectory."""
import argparse,json,shutil,os,sys
from pathlib import Path
import numpy as np,torch,mujoco
from scipy.spatial.transform import Rotation
from demo_human_surface import load_surface
from fit_demo_dreamcontrol_hands import belongs
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('sequence',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame',type=int,required=True);p.add_argument('--initial-candidate',type=Path);a=p.parse_args()
src=a.source.resolve();out=a.destination.resolve();out.mkdir(parents=True,exist_ok=False);f=a.frame
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json','human_surface_settings.json']:
 if (src/name).exists():shutil.copy2(src/name,out/name)
for name in ['environment','human_surface_model.npz']:
 if (src/name).exists():(out/name).symlink_to((src/name).resolve(),target_is_directory=(src/name).is_dir())
if (src.parent/'shared_scene.json').exists():shutil.copy2(src.parent/'shared_scene.json',out.parent/'shared_scene.json')
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite,SmplxLiteSmplN24,SmplxLiteCoco17
device='cuda';model=load_surface(SmplxLite().to(device).eval(),src);h=dict(np.load(src/'human_parameters.npz'));seq=np.load(a.sequence);meta=json.loads((src/'retarget_receipt.json').read_text())
if not np.array_equal(seq['faces'],model.faces):raise ValueError('Surface topology mismatch')
t=lambda x:torch.tensor(np.array(x),dtype=torch.float32,device=device)
params={k:t(h['incam_'+k][f:f+1]) for k in ['body_pose','betas','global_orient','transl']};other=t(h['incam_other_pose'][f:f+1]);offset=t(seq['offsets'][f]);model.other_default_pose=other
detector_path=Path.home()/'kevin/eval_videos/demo_reconstruction'/src.name/'preprocess/vitpose.pt'
detector=torch.load(detector_path,map_location='cpu')[f].numpy()
image_ids=[6,8,10]  # COCO right shoulder, elbow and wrist.
observed=t(detector[image_ids,:2]);confidence=t(detector[image_ids,2])
confidence=confidence.square()*(confidence>=.5)
if float(confidence.sum())==0:raise ValueError('No confident observed right-arm joints')
image_model=SmplxLiteCoco17().float().to(device).eval();K=t(h['K_fullimg'][f])
def image_residual(pose,fingers):
 image_model.other_default_pose=fingers
 joints=image_model(**dict(params,body_pose=pose))[0,image_ids]
 pixels=joints@K.T;pixels=pixels[:,:2]/pixels[:,2:].clamp_min(.1)
 return pixels-observed
with torch.no_grad():initial_image_error=image_residual(params['body_pose'],other).norm(dim=-1).cpu().numpy()
R=t(meta['camera_to_robotworld_rotation']);scale=meta['human_to_robot_scale'];origin=t(meta['camera_position']);obj=np.load(src/'object_motion.npz')
m=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));d=mujoco.MjData(m);d.mocap_pos[0]=obj['position'][f];d.mocap_quat[0]=obj['quaternion_wxyz'][f];mujoco.mj_kinematics(m,d)
oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object');geoms=[g for g in range(m.ngeom) if m.geom_bodyid[g]==oid and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_CYLINDER and m.geom_contype[g]]
if not geoms:raise ValueError('Pilot requires cylindrical bottle colliders')
# Fit contacts to the main vessel, but retain the cap in penetration checks.
g=max(geoms,key=lambda i:float(m.geom_size[i,0]**2*m.geom_size[i,1]));center=t(d.geom_xpos[g]);rotation=t(d.geom_xmat[g].reshape(3,3));radius=float(m.geom_size[g,0]);half_height=float(m.geom_size[g,1]);labels=model.lbs_weights.argmax(1)
colliders=[(t(d.geom_xpos[i]),t(d.geom_xmat[i].reshape(3,3)),float(m.geom_size[i,0]),float(m.geom_size[i,1])) for i in geoms]
digit_ids=[torch.where(labels==j)[0] for j in [42,45,54]];hand_ids=torch.where((labels==21)|(labels>=40))[0]
arm_mask=torch.isin(labels,torch.tensor([14,17,19,21,*range(40,55)],device=device));arm_ids=torch.where(arm_mask)[0]
surface_faces=torch.tensor(np.asarray(model.faces,dtype=np.int64),device=device)
arm_faces=surface_faces[arm_mask[surface_faces].any(-1)]
pelvis=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'pelvis')
scene_boxes=[(t(d.geom_xpos[i]),t(d.geom_xmat[i].reshape(3,3)),t(m.geom_size[i])) for i in range(m.ngeom)
             if m.geom_contype[i] and m.geom_type[i]==mujoco.mjtGeom.mjGEOM_BOX and not belongs(m,int(m.geom_bodyid[i]),pelvis) and not belongs(m,int(m.geom_bodyid[i]),oid)]
def scene_violation(vertices):
 world=(vertices+offset)@R.T*scale+origin
 triangles=world[arm_faces]
 samples=[world[arm_ids],triangles.mean(1)]
 # Vertex/centroid clearance alone misses a triangle crossing a box corner.
 # Sample each edge too; the independent exact triangle-box audit remains
 # authoritative rather than treating these optimization samples as proof.
 for first,second in [(0,1),(1,2),(2,0)]:
  for fraction in [.25,.5,.75]:samples.append(triangles[:,first]*(1-fraction)+triangles[:,second]*fraction)
 samples=torch.cat(samples,0)
 distances=[]
 triangle_violations=[]
 for center,rotation,size in scene_boxes:
  q=((samples-center)@rotation).abs()-size
  distances.append(q.clamp_min(0).norm(dim=-1)+q.amax(-1).clamp_max(0))
  # Complete triangle/box separating axes catch interior crossings that
  # finite edge samples miss. Degenerate axes cannot establish separation.
  tri=(triangles-center)@rotation
  edges=torch.stack([tri[:,1]-tri[:,0],tri[:,2]-tri[:,1],tri[:,0]-tri[:,2]],1)
  basis=torch.eye(3,device=device)
  normal=torch.linalg.cross(edges[:,0],edges[:,1],dim=-1)[:,None]
  cross=torch.linalg.cross(edges[:,:,None,:].expand(-1,-1,3,-1),basis[None,None].expand(len(tri),3,-1,-1),dim=-1).reshape(-1,9,3)
  axes=torch.cat([basis[None].expand(len(tri),-1,-1),normal,cross],1)
  norms=axes.norm(dim=-1);axes=axes/norms.clamp_min(1e-12)[:,:,None]
  projected=torch.einsum('nvc,nac->nav',tri,axes)
  radius=(axes.abs()*size).sum(-1)
  gap=torch.maximum(projected.amin(-1)-radius,-radius-projected.amax(-1))
  gap=gap.masked_fill(norms<1e-10,-torch.inf).amax(-1)
  triangle_violations.append((.0002-gap).clamp_min(0))
 sdf=torch.stack(distances).amin(0)
 return torch.cat([(.0002-sdf).clamp_min(0),*triangle_violations]),(-sdf).clamp_min(0).max()
with torch.no_grad():original=model(**params)[0];initial=(original+offset)@R.T*scale+origin
initial_local=(initial-center)@rotation;wrist=t(h['incam_joints_smpl24'][f,21])@R.T*scale+origin;radial=(wrist-center)@rotation;theta=float(torch.atan2(radial[1],radial[0]).cpu())
targets=[]
for ids,angle in zip(digit_ids,[theta-1.6,theta-1.5,theta+1.6]):
 height=float(initial_local[ids,2].mean().clamp(-half_height+.02,half_height-.02).cpu());targets.append(t([(radius+.001)*np.cos(angle),(radius+.001)*np.sin(angle),height]))
body_indices=torch.tensor([3*(j-1)+k for j in [14,17,19,21] for k in range(3)],device=device);finger_indices=torch.arange(54,99,device=device)
delta=torch.zeros(57,device=device,requires_grad=True);optim=torch.optim.Adam([delta],lr=.015);best=None
# Monocular depth errors can require more articulation than the original
# 20-degree pilot box. Preserve image evidence and physical gates while
# allowing collar/arm/wrist corrections within these explicit finite bounds.
body_limit=t([.7]*3+[.9]*6+[1.2]*3)
def clamp_delta():
 delta[:12].copy_(torch.maximum(torch.minimum(delta[:12],body_limit),-body_limit));delta[12:48].clamp_(-1.2,1.2);delta[48:].clamp_(-1.57,1.57)
if a.initial_candidate:
 seed=json.loads((a.initial_candidate/'human_grasp_candidate.json').read_text())
 if seed['frame']!=f or Path(seed['source']).resolve()!=src:raise ValueError('Initial candidate has different source or frame')
 with torch.no_grad():
  delta.copy_(t(seed['body_delta_rad']+seed['finger_delta_rad']))
  clamp_delta()
def evaluate():
 pose=params['body_pose'].clone();pose[:,body_indices]+=delta[:12];fingers=other.clone();fingers[:,finger_indices]+=delta[12:];model.other_default_pose=fingers
 vertices=model(**dict(params,body_pose=pose))[0];world=(vertices+offset)@R.T*scale+origin;local=(world-center)@rotation
 distances=[]
 for c,r,rad,height in colliders:
  v=(world-c)@r;q=torch.stack([v[:,:2].norm(dim=-1)-rad,v[:,2].abs()-height],dim=-1)
  distances.append(q.clamp_min(0).norm(dim=-1)+q.amax(-1).clamp_max(0))
 sdf=torch.stack(distances).amin(0)
 return pose,fingers,vertices,local,sdf
for step in range(3000):
 if step==500:
  with torch.no_grad():delta.copy_(best[1])
  optim=torch.optim.Adam([delta],lr=.001)
 optim.zero_grad();pose,fingers,vertices,local,sdf=evaluate()
 contact=sum(((local[ids].mean(0)-target)**2).sum() for ids,target in zip(digit_ids,targets))
 violation=(.0002-sdf[hand_ids]).clamp_min(0)
 # A mean alone dilutes a localized penetrating fingertip across the hand.
 collision=violation.square().mean()+violation.square().amax()
 image_error=image_residual(pose,fingers)/100.
 image_loss=(image_error.square().sum(-1)*confidence).sum()/confidence.sum()
 patches=torch.stack([sdf[ids].abs().topk(min(6,len(ids)),largest=False).values.mean() for ids in digit_ids])
 scene_gap,_=scene_violation(vertices)
 patch_error=(patches-.0002).square()
 # A distant thumb must not be traded for a slightly better image prior.
 # Independent zero-intersection and contact checks still gate this candidate.
 loss=contact*100+collision*1e6+image_loss+100000*(patch_error.mean()+patch_error.max())+1e8*(scene_gap.square().mean()+scene_gap.square().max())+.002*delta[:12].square().sum()+.0001*delta[12:].square().sum()
 if best is None or float(loss.detach())<best[0]:best=(float(loss.detach()),delta.detach().clone())
 loss.backward();optim.step()
 with torch.no_grad():clamp_delta()
 if step%100==0:print('HUMAN_GRASP',step,float(loss.detach()),float((-sdf[hand_ids]).clamp_min(0).max().detach()),flush=True)
with torch.no_grad():delta.copy_(best[1]);pose,fingers,vertices,local,sdf=evaluate();body_delta=delta[:12].cpu().numpy();finger_delta=delta[12:].cpu().numpy();reference=vertices.cpu().numpy();final_image_error=image_residual(pose,fingers).norm(dim=-1).cpu().numpy();_,scene_depth=scene_violation(vertices)
for coordinate in ['incam','global']:
 h[coordinate+'_body_pose']=h[coordinate+'_body_pose'].copy();h[coordinate+'_body_pose'][f,body_indices.cpu().numpy()]+=body_delta
 h[coordinate+'_other_pose']=h[coordinate+'_other_pose'].copy();h[coordinate+'_other_pose'][f,finger_indices.cpu().numpy()]+=finger_delta
jmodel=SmplxLiteSmplN24().to(device).eval()
for coordinate in ['incam','global']:
 jmodel.other_default_pose=t(h[coordinate+'_other_pose'][f:f+1])
 with torch.no_grad():h[coordinate+'_joints_smpl24'][f]=jmodel(**{k:t(h[coordinate+'_'+k][f:f+1]) for k in ['body_pose','betas','global_orient','transl']})[0].cpu().numpy()
np.savez(out/'human_parameters.npz',**h);np.savez(out/'surface_corrective.npz',reference_vertices=reference,offset=offset.cpu().numpy(),faces=model.faces,source_frame=f)
motion=dict(np.load(src/'g1_motion.npz'));motion['target_joints_zup']=h['incam_joints_smpl24']@np.array(meta['camera_to_robotworld_rotation']).T*scale+np.array(meta['camera_position']);np.savez(out/'g1_motion.npz',**motion)
report=dict(frame=f,candidate_only=True,only_one_frame_changed=True,temporal_continuity_not_validated=True,source=str(src),body_delta_rad=body_delta.tolist(),finger_delta_rad=finger_delta.tolist(),digit_minimum_absolute_gap_m=[float(sdf[ids].abs().min().detach()) for ids in digit_ids],maximum_hand_penetration_m=float((-sdf[hand_ids]).clamp_min(0).max().detach()),self_collision_and_scene_audit_required=True)
report.update(observed_right_arm_keypoints=detector[image_ids].tolist(),right_arm_image_error_before_px=initial_image_error.tolist(),right_arm_image_error_after_px=final_image_error.tolist(),source_image_prior=True)
report.update(right_arm_static_box_penetration_m=float(scene_depth),scene_samples='Right-arm vertices, triangle centroids and quarter-edge samples; independent exact triangle-box audit required')
report['initial_candidate']=str(a.initial_candidate) if a.initial_candidate else None
report['body_correction_bounds_rad']=body_limit.cpu().tolist()
report['finger_correction_bounds_rad']=[1.2]*36+[1.57]*9
report['contact_patch_weight']=100000
(out/'human_grasp_candidate.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
