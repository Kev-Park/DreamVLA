"""Audited native-joint adapters for full SAM Body and chunked JOSH outputs.

No pose fitting, smoothing, floor tilt optimization, or scene correction.
Camera-down Y is converted to robot-up Z; camera-up is an explicit gravity proxy.
"""
import hashlib,json,sys
from pathlib import Path
import cv2,numpy as np,torch
torch.set_num_threads(1)
root=Path.home()/'kevin';study=root/'eval_videos/motion_extraction_20261217'
method,name=('josh',sys.argv[1]) if len(sys.argv)==2 else sys.argv[1:3]
source=study/f'{method}_full/{name}'
report=json.loads((source/'numeric_validation.json').read_text());assert report['passed']
out=study/f'holosoma_{method}';(out/'inputs').mkdir(parents=True,exist_ok=True)
view=out/f'review/{name}';view.mkdir(parents=True,exist_ok=True)
dest=out/f'inputs/{name}.npz';assert not dest.exists(),dest
cap=cv2.VideoCapture(str(root/f'incoming/demo_vid/{name}.mov'));W=int(cap.get(3));H=int(cap.get(4));cap.release()
N=report['frames'];R=np.tile(np.eye(3),(N,1,1));C=np.zeros((N,3));extra={}
axis=np.array([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]])
if method=='sam3d':
 assert report.get('image_format')=='RGB ndarray, converted from OpenCV BGR before official estimator','Only corrected RGB inference is eligible'
 m=torch.jit.load(str(root/'models/motion_sam3d_body/assets/mhr_model.pt'),map_location='cpu')
 names=m.get_joint_names();assert len(names)==127 and names[0]=='body_world'
 # Anatomical correspondences to Holosoma's canonical SMPL-X body order.
 mapping=['root','l_upleg','r_upleg','c_spine1','l_lowleg','r_lowleg','c_spine2','l_foot','r_foot','c_spine3','l_ball','r_ball','c_neck','l_clavicle','r_clavicle','c_head','l_uparm','r_uparm','l_lowarm','r_lowarm','l_wrist','r_wrist']
 indices=[names.index(n) for n in mapping];camera=[];shapes=[];params=[];intrinsics=[];projection_errors=[];hashes=[]
 assert not report['ambiguous_frames'],report['ambiguous_frames']
 for record in report['records']:
  path=source/f'frame_{record["frame"]:06d}_person{record["selected_person"]}.npz';d=np.load(path)
  camera.append(d['pred_joint_coords'][indices]+d['pred_cam_t'])
  shapes.append(d['shape_params']);params.append(d['mhr_model_params'])
  focal=float(d['focal_length']);K=np.array([[focal,0,W/2],[0,focal,H/2],[0,0,1.]])
  kp=d['pred_keypoints_3d']+d['pred_cam_t'];uv=kp@K.T;uv=uv[:,:2]/uv[:,2:]
  projection_errors.append(float(np.max(np.linalg.norm(uv-d['pred_keypoints_2d'],axis=1))))
  intrinsics.append(K);hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
 camera=np.stack(camera);K=np.stack(intrinsics);world=camera.copy()
 assert max(projection_errors)<.02,max(projection_errors)
 neutral_params=torch.tensor(np.median(params,axis=0),dtype=torch.float32)[None];neutral_params[:,:136]=0
 with torch.no_grad():verts,_=m(torch.tensor(np.median(shapes,axis=0),dtype=torch.float32)[None],neutral_params,torch.zeros(1,72))
 height=float(verts[0,:,1].max()-verts[0,:,1].min())/100
 extra={'native_joint_names':names,'canonical_mapping':mapping,'indices':indices,'projection_max_error_px':max(projection_errors),'source_frame_sha256':hashes,'world_frame':'static camera frame, no independent global camera/gravity recovery','height_provenance':'Neutral MHR vertex extent with median extracted identity and scale; zero pose parameters; cm converted to m'}
elif method=='josh':
 import joblib
 from smplx import SMPL
 from smplx.lbs import vertices2joints
 body=SMPL(model_path=str(root/'motion_extractors/JOSH/data/smpl'))
 camera=[];world=[];rotations=[];translations=[];intrinsics=[];betas_all=[];boundaries=[];last_camera=None
 for chunk in report['chunks']:
  folder=source/chunk['directory'];scene=joblib.load(folder/'scene.pkl');tracks=chunk['tracks']
  full=[t for t in tracks if t['frames']==list(range(chunk['start'],chunk['start']+chunk['frames']))]
  assert len(full)==1,('Need unambiguous full person track',name,tracks)
  d=np.load(folder/full[0]['file'],allow_pickle=True).item()
  as_tensor=lambda x:torch.as_tensor(x,dtype=torch.float32)
  rot=as_tensor(d['pred_rotmat']);betas=as_tensor(d['pred_shape']);trans=as_tensor(d['pred_trans']).reshape(-1,3)
  with torch.no_grad():
   human=body(body_pose=rot[:,1:],global_orient=rot[:,[0]],betas=betas,transl=trans,pose2rot=False)
   joints=vertices2joints(body.J_regressor,human.vertices).numpy()[:,:22]
  cam=np.asarray(scene['pred_cam']).copy()
  if last_camera is not None:
   assert chunk['start']==len(camera)-1,(chunk,len(camera))
   cam=last_camera@cam;take=slice(1,None);boundaries.append(len(camera))
  else:take=slice(None)
  last_camera=cam[-1].copy()
  world_chunk=np.einsum('tij,tkj->tki',cam[:,:3,:3],joints)+cam[:,None,:3,3]
  # Undo the same aspect-preserving resize and centered patch-grid crop as upstream.
  resized_w=512;resized_h=round(H*512/W);crop_h=int(scene['depth_hw'].shape[-2]);crop_w=int(scene['depth_hw'].shape[-1])
  k=np.asarray(scene['intrinsics']).copy();k=k[0] if k.ndim==3 else k
  k[0,2]+=(resized_w-crop_w)//2;k[1,2]+=(resized_h-crop_h)//2
  k[0,:]*=W/resized_w;k[1,:]*=H/resized_h
  camera.extend(joints[take]);world.extend(world_chunk[take]);rotations.extend(cam[take,:3,:3]);translations.extend(cam[take,:3,3]);intrinsics.extend([k]*len(joints[take]));betas_all.extend(betas[take].numpy())
 camera=np.stack(camera);world=np.stack(world);R=np.stack(rotations);C=np.stack(translations);K=np.stack(intrinsics)
 with torch.no_grad():neutral=body(betas=torch.tensor(np.median(betas_all,axis=0),dtype=torch.float32)[None]).vertices.numpy()[0]
 height=float(np.ptp(neutral[:,1]))
 extra={'chunk_boundaries':boundaries,'aggregation':'Upstream camera chaining with shared frame; later chunk first frame omitted; optimized camera-space SMPL joints transformed directly to world','boundary_root_steps_m':[float(np.linalg.norm(world[b,0]-world[b-1,0])) for b in boundaries], 'world_frame':'First optimized camera frame; camera-up gravity proxy, no extra alignment','height_provenance':'Neutral SMPL vertex extent from median optimized shape'}
else:raise ValueError(method)
assert len(camera)==len(world)==N and np.isfinite(world).all()
assert np.max(np.abs(R@R.swapaxes(-1,-2)-np.eye(3)))<1e-3,'Invalid camera rotations'
assert 1.3<height<2.3,height
zup=world@axis.T;zmin=float(zup[:,[10,11],2].min());offset=zmin-.1 if zmin>=.1 else zmin
np.savez(dest,global_joint_positions=zup,height=height,fps=30.,time=np.arange(N)/30.)
receipt={'method':method,'frames':N,'fps':30,'source':str(source),'axis_rotation':axis.tolist(),'human_height_m':height,'holosoma_scale':1.32/height,'holosoma_floor_offset_before_scaling':offset,'smoothing_applied':False,'scene_collision_constraints':False,'finger_retargeting':False,**extra}
(out/f'inputs/{name}.receipt.json').write_text(json.dumps(receipt,indent=2))
np.savez(view/'view_inputs.npz',camera_joints=camera,global_joints=world,K=K,camera_to_global_rotation=R,camera_global_position=C)
(view/'camera_registration.json').write_text(json.dumps({'method':method,'world_frame':extra['world_frame'],'camera_poses':'Per-frame recovered cameras for JOSH; identity/static for SAM Body','principal_point_rendering':'Human projection uses complete K; robot view assumes centered principal point'},indent=2))
print('HOLOSOMA_INPUT_READY',method,name,N,height,flush=True)
