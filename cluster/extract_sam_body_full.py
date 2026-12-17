"""Full framewise SAM Body inference; retain all detections and identity evidence."""
import hashlib,json,sys,time
from pathlib import Path
import cv2,numpy as np,torch
root=Path.home()/'kevin';study=root/'eval_videos/motion_extraction_20261217'
sys.path.insert(0,str(root/'motion_extractors/sam-3d-body'))
from sam_3d_body import load_sam_3d_body,SAM3DBodyEstimator
from tools.build_detector import HumanDetector
from tools.build_fov_estimator import FOVEstimator
torch.set_num_threads(1)
assets=root/'models/motion_sam3d_body'
model,config=load_sam_3d_body(str(assets/'model.ckpt'),device='cuda',mhr_path=str(assets/'assets/mhr_model.pt'))
estimator=SAM3DBodyEstimator(model,config,human_detector=HumanDetector('vitdet',device='cuda'),fov_estimator=FOVEstimator('moge2',device='cuda',path=str(root/'models/motion_moge2/model.pt')))
def iou(a,b):
 lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:]);inter=np.maximum(hi-lo,0).prod()
 return float(inter/((a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-inter+1e-9))
for index in (list(map(int,sys.argv[1:])) or list(range(1,7))):
 name=f'clip{index:02d}';out=study/f'sam3d_full/{name}';out.mkdir(parents=True,exist_ok=True)
 if (out/'numeric_validation.json').exists():continue
 source=root/f'incoming/demo_vid/{name}.mov';cap=cv2.VideoCapture(str(source))
 fps=cap.get(cv2.CAP_PROP_FPS);count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));assert abs(fps-30)<.01
 records=[];previous=None;started=time.time()
 for frame_idx in range(count):
  ok,frame=cap.read();assert ok,(name,frame_idx)
  record_path=out/f'frame_{frame_idx:06d}.json'
  if record_path.exists():
   record=json.loads(record_path.read_text());previous=np.array(record['selected_bbox']);records.append(record);continue
  predictions=estimator.process_one_image(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),bbox_thr=.8,use_mask=False)
  assert predictions,f'No detection: {name} frame {frame_idx}; no interpolation substituted'
  boxes=[np.asarray(r['bbox']) for r in predictions]
  scores=[float(np.prod(b[2:]-b[:2])) if previous is None else iou(previous,b) for b in boxes]
  selected=int(np.argmax(scores));ambiguous=len(scores)>1 and previous is not None and sorted(scores)[-1]-sorted(scores)[-2]<.1
  assert previous is None or scores[selected]>.2,(name,frame_idx,'identity discontinuity',scores)
  arrays={}
  for person,result in enumerate(predictions):
   values={}
   for key,value in result.items():
    if isinstance(value,torch.Tensor):value=value.detach().cpu().numpy()
    if isinstance(value,(np.ndarray,np.generic,float,int)):
     value=np.asarray(value);assert np.isfinite(value).all(),(name,frame_idx,person,key);values[key]=value
   for key in ['pred_keypoints_3d','pred_joint_coords','mhr_model_params','pred_cam_t','focal_length']:assert key in values,key
   path=out/f'frame_{frame_idx:06d}_person{person}.npz';np.savez(path,**values)
   if person==selected:arrays=values
  previous=boxes[selected]
  record={'frame':frame_idx,'selected_person':selected,'selected_bbox':previous.tolist(),'detections':len(predictions),'identity_scores':scores,'ambiguous':ambiguous,'timestamp_seconds':frame_idx/fps}
  record_path.write_text(json.dumps(record));records.append(record)
  if frame_idx%10==0:print('SAM_PROGRESS',name,frame_idx+1,count,'elapsed_s',round(time.time()-started,1),flush=True)
 cap.release()
 assert len(records)==count
 report={'passed':True,'frames':count,'fps':fps,'image_format':'RGB ndarray, converted from OpenCV BGR before official estimator','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'temporal_smoothing_applied':False,'identity_selection':'Largest first detection, then maximum bbox IoU; every detection preserved','ambiguous_frames':[r['frame'] for r in records if r['ambiguous']],'records':records}
 (out/'numeric_validation.json').write_text(json.dumps(report,indent=2));print('SAM_FULL_READY',name,count,flush=True)
