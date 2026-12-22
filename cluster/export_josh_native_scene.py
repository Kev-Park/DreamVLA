"""Export saved JOSH-optimized, Pi3X-initialized colored surface points."""
import hashlib,json,sys
from pathlib import Path
import joblib,numpy as np,open3d as o3d

base=Path.home()/'kevin/eval_videos';study=base/'motion_extraction_20261217';clip=sys.argv[1]
src=study/'josh_full'/clip;out=base/'josh_native_scene_review_20261221'/clip;out.mkdir(parents=True,exist_ok=False)
report=json.loads((src/'numeric_validation.json').read_text());assert report['passed']
points=[];colors=[];chunks=[];last=None;inputs=[src/'numeric_validation.json']
view=np.load(study/f'holosoma_josh/review/{clip}/view_inputs.npz')
for chunk in report['chunks']:
 path=src/chunk['directory']/'scene.pkl';inputs.append(path);d=joblib.load(path)
 cams=d['pred_cam'].copy()
 if last is not None:cams=last@cams
 last=cams[-1].copy();start=chunk['start'];K=np.asarray(d['intrinsics']);records=0
 assert np.allclose(cams[:,:3,:3],view['camera_to_global_rotation'][start:start+len(cams)],atol=1e-5)
 assert np.allclose(cams[:,:3,3],view['camera_global_position'][start:start+len(cams)],atol=1e-5)
 for j,f in enumerate(d['img_idx']):
  if chunks and j==0:continue
  depth=d['depth_hw'][j];conf=d['conf_hw'][j];rgb=d['rgb_hw3'][j];h,w=depth.shape
  yy,xx=np.indices((h,w));pixels=np.stack([xx,yy,np.ones_like(xx)],axis=-1)
  local=(pixels@np.linalg.inv(K).T)*depth[:,:,None]
  valid=(conf>.1)&(depth>0)&np.isfinite(local).all(-1)
  xyz=local[valid]@cams[f,:3,:3].T+cams[f,:3,3]
  points.append(xyz);colors.append(rgb[valid]);records+=len(xyz)
 chunks.append({'source':str(path),'start':start,'valid_points':records,'intrinsics':K.tolist()})
cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(np.concatenate(points));cloud.colors=o3d.utility.Vector3dVector(np.concatenate(colors))
cloud=cloud.voxel_down_sample(voxel_size=.01)
xyz=np.asarray(cloud.points);rgb=np.clip(np.asarray(cloud.colors)*255,0,255).astype(np.uint8)
assert len(xyz)>1000 and np.isfinite(xyz).all()
receipt=study/f'holosoma_josh/inputs/{clip}.receipt.json';inputs.append(receipt);meta=json.loads(receipt.read_text())
axis=np.asarray(meta['axis_rotation']);scale=meta['holosoma_scale'];offset=meta['holosoma_floor_offset_before_scaling']
world=(xyz@axis.T-[0,0,offset])*scale
np.savez(out/'scene_points.npz',points=world.astype(np.float32),colors=rgb)
o3d.io.write_point_cloud(str(out/'josh_native_points.ply'),cloud,write_ascii=False,compressed=False)
data={'complete':True,'clip':clip,'frames':report['frames'],'points':len(world),'chunks':chunks,'confidence_threshold':.1,'voxel_size_native_m':.01,
 'input_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
 'scene_type':'Saved JOSH-optimized geometry initialized by Pi3X, not raw Pi3X inference',
 'registration':'Same chunk camera chaining and Holosoma axis/floor/height transform as existing robot trajectory; no parametric-room registration',
 'appearance':'Colors from saved RGB observations; no invented geometry, texture completion, or watertight meshing',
 'collision_limitations':'An incomplete point cloud is not a solid collision model; previous robot self-collision/continuity reports remain applicable, scene penetration is not certified',
 'source_motion_modified':False,'accepted':False}
(out/'scene_receipt.json').write_text(json.dumps(data,indent=2));print('SCENE_EXPORTED',clip,len(world),flush=True)
