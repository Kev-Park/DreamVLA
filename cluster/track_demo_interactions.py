"""Per-clip video evidence for interactions; no fixed-duration contact schedule.

Sparse forward/backward-checked optical flow initialized on source object ROIs.
The output is an auditable tracking candidate, not a certified segmentation.
"""
import json
from pathlib import Path
import cv2,numpy as np
from scipy.ndimage import median_filter

ROOT=Path.home()/'kevin';OUT=ROOT/'eval_videos/demo_interaction_review'
ROIS={1:[750,430,64,150],2:[775,438,65,150],3:[620,750,45,115],4:[620,740,47,115],5:[530,655,280,220],6:[520,650,280,220]}
END_ROIS={1:[618,380,50,143],2:[625,411,52,150],3:[483,340,45,140],4:[488,320,47,135],5:[622,304,303,196],6:[630,300,300,195]}

def track(frames,start,roi,direction):
 box=np.array(roi,dtype=float);result={start:(box.copy(),1.,0)};previous=cv2.cvtColor(frames[start],cv2.COLOR_BGR2GRAY)
 points=None
 for i in range(start+direction,len(frames) if direction>0 else -1,direction):
  current=cv2.cvtColor(frames[i],cv2.COLOR_BGR2GRAY)
  if points is None or len(points)<15:
   mask=np.zeros_like(previous);x,y,w,h=box;lo=np.maximum([x+3,y+3],0).astype(int);hi=np.minimum([x+w-3,y+h-3],[previous.shape[1],previous.shape[0]]).astype(int)
   mask[lo[1]:hi[1],lo[0]:hi[0]]=255
   points=cv2.goodFeaturesToTrack(previous,120,.02,5,mask=mask)
  confidence=0.;count=0
  if points is not None and len(points)>=5:
   new,ok,_=cv2.calcOpticalFlowPyrLK(previous,current,points,None,winSize=(25,25),maxLevel=3)
   back,okback,_=cv2.calcOpticalFlowPyrLK(current,previous,new,None,winSize=(25,25),maxLevel=3)
   valid=(ok[:,0]>0)&(okback[:,0]>0)&(np.linalg.norm(back[:,0]-points[:,0],axis=1)<1.5)
   a=points[valid,0];b=new[valid,0]
   if len(a)>=5:
    matrix,inliers=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=2.)
    if matrix is not None:
     scale=np.linalg.norm(matrix[:,0]);delta=(matrix[:,:2]@(box[:2]+box[2:]/2)+matrix[:,2])-(box[:2]+box[2:]/2)
     good=inliers[:,0]>0;count=int(good.sum());confidence=float(count/len(points))
     if .96<scale<1.04 and np.linalg.norm(delta)<40:
      center=box[:2]+box[2:]/2+delta;box[2:]*=scale;box[:2]=center-box[2:]/2;points=b[good,None].astype(np.float32)
     else:confidence=0.;points=None
    else:points=None
   else:points=None
  else:points=None
  result[i]=(box.copy(),confidence,count);previous=current
 return result

def process(clip):
 cap=cv2.VideoCapture(str(ROOT/f'incoming/demo_vid/clip{clip:02d}.mov'));frames=[]
 while True:
  ok,f=cap.read()
  if not ok:break
  frames.append(f)
 cap.release();assert frames
 start=int(len(frames)*.1);records=track(frames,start,ROIS[clip],1);records.update(track(frames,start,ROIS[clip],-1))
 boxes=np.array([records[i][0] for i in range(len(frames))]);quality=np.array([records[i][1] for i in range(len(frames))])
 backward=track(frames,len(frames)-1,END_ROIS[clip],-1)
 reverse=np.array([backward[i][0] for i in range(len(frames))]);reverse_q=np.array([backward[i][1] for i in range(len(frames))])
 disagreement=np.linalg.norm(boxes[:,:2]+boxes[:,2:]/2-reverse[:,:2]-reverse[:,2:]/2,axis=1)
 low,high=int(len(frames)*.25),int(len(frames)*.8)
 join=low+int(np.argmin(disagreement[low:high]));left=max(0,join-8);right=min(len(frames)-1,join+8)
 for i in range(left,right+1):
  u=(i-left)/max(1,right-left);u=u*u*(3-2*u);boxes[i]=(1-u)*boxes[i]+u*reverse[i];quality[i]=min(quality[i],reverse_q[i])*np.exp(-disagreement[i]/40)
 boxes[right+1:]=reverse[right+1:];quality[right+1:]=reverse_q[right+1:]
 centers=boxes[:,:2]+boxes[:,2:]/2
 centers=median_filter(centers,size=(5,1));speed=np.linalg.norm(np.gradient(centers,axis=0),axis=1)
 baseline=np.median(centers[:start+1],axis=0);departed=(np.linalg.norm(centers-baseline,axis=1)>10)&(quality>.3)
 onset=next((i for i in range(len(frames)-6) if departed[i:i+6].all()),None)
 settled=None
 if onset is not None:
  for i in range(onset+15,len(frames)-12):
   if np.linalg.norm(centers[i]-baseline)>40 and np.percentile(speed[i:],90)<1.2 and np.mean(quality[i:]>.3)>.7:
    settled=i;break
 dest=OUT/f'clip{clip:02d}';dest.mkdir(parents=True,exist_ok=True)
 data=dict(clip=clip,frames=len(frames),fps=30,seed_frame=start,seed_roi=ROIS[clip],end_seed_roi=END_ROIS[clip],join_frame=join,join_disagreement_px=float(disagreement[join]),boxes_xywh=boxes.tolist(),confidence=quality.tolist(),moving_onset_frame=onset,settled_tail_candidate=settled,low_confidence_frames=np.where(quality<.3)[0].tolist(),method='Two source-anchored tracks, from start and end; forward/backward-checked sparse Lucas-Kanade flow with robust local affine motion, reconciled at minimum center discrepancy',limitations=['Occlusion can contaminate/reduce tracked features','Stable tracked texture does not prove release or a grasp','No independent 3D object orientation from this pass'],review_required=True)
 (dest/'tracking.json').write_text(json.dumps(data,indent=2))
 samples=np.linspace(0,len(frames)-1,20).astype(int);tiles=[]
 for i in samples:
  im=frames[i].copy();x,y,w,h=boxes[i].astype(int);color=(30,230,30) if quality[i]>=.3 else (20,50,240)
  cv2.rectangle(im,(x,y),(x+w,y+h),color,3);cv2.putText(im,f'clip {clip} frame {i} q={quality[i]:.2f}',(20,35),cv2.FONT_HERSHEY_SIMPLEX,.8,color,2)
  tiles.append(cv2.resize(im,(488,384)))
 montage=np.concatenate([np.concatenate(tiles[j:j+5],axis=1) for j in range(0,20,5)],axis=0)
 cv2.imwrite(str(dest/'tracking_review.png'),montage,[cv2.IMWRITE_PNG_COMPRESSION,0])
 print('TRACK',clip,'onset',onset,'settled',settled,'low_confidence',int((quality<.3).sum()),flush=True)

if __name__=='__main__':
 cv2.setNumThreads(1)
 for clip in range(1,7):process(clip)
