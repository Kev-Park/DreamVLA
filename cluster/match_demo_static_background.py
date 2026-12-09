"""Match static left-room image evidence across clips; no scene/image warping."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('source',type=Path)
p.add_argument('destination',type=Path)
a=p.parse_args()
dst=a.destination.resolve();dst.mkdir(parents=True,exist_ok=False)
cv2.setNumThreads(1)
images=[cv2.imread(str(a.source/f'clip{i:02d}/source_start.png')) for i in range(1,7)]
if any(im is None for im in images):raise ValueError('Missing source image')
sift=cv2.SIFT_create(nfeatures=4000)
features=[]
for im in images:
    mask=np.zeros(im.shape[:2],np.uint8)
    mask[:,:400]=255 # Static stand/background robot; excludes the acting human.
    features.append(sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask))
kp0,desc0=features[0]
ann=json.loads(Path(__file__).with_name('demo_v12_annotations.json').read_text())['mobile_stand']
source_landmarks=np.array(ann['base_corners']+[ann['mast_foot'],ann['mast_center_at_height']],np.float32)
rows=[]
for i,(kp,desc) in enumerate(features[1:],start=2):
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    forward=matcher.knnMatch(desc0,desc,k=2)
    backward=matcher.knnMatch(desc,desc0,k=2)
    reverse={pair[0].queryIdx:pair[0].trainIdx for pair in backward if len(pair)==2 and pair[0].distance<.75*pair[1].distance}
    matches=[pair[0] for pair in forward if len(pair)==2 and pair[0].distance<.75*pair[1].distance and reverse.get(pair[0].trainIdx)==pair[0].queryIdx]
    source=np.array([kp0[m.queryIdx].pt for m in matches],np.float32)
    target=np.array([kp[m.trainIdx].pt for m in matches],np.float32)
    if len(matches)<12:raise ValueError(f'Too few mutual matches in clip{i:02d}')
    H,inliers=cv2.findHomography(source,target,cv2.RANSAC,3.0,maxIters=10000,confidence=.999)
    if H is None:raise ValueError(f'No background correspondence model in clip{i:02d}')
    keep=inliers[:,0].astype(bool)
    predicted=cv2.perspectiveTransform(source[None],H)[0]
    errors=np.linalg.norm(predicted-target,axis=-1)
    landmarks=cv2.perspectiveTransform(source_landmarks[None],H)[0]
    # Spatially local support matters: a low global fit error cannot certify
    # extrapolated, occluded or out-of-frame landmarks on a nonplanar assembly.
    distances=np.linalg.norm(source[keep,None,:]-source_landmarks[None,:,:],axis=-1)
    support=(distances<75).sum(0)
    nearest=distances.min(0)
    row=dict(clip=i,source_clip=1,mutual_matches=len(matches),inliers=int(keep.sum()),
             inlier_fraction=float(keep.mean()),inlier_rmse_px=float(np.sqrt(np.mean(errors[keep]**2))),
             inlier_max_error_px=float(errors[keep].max()),homography=H.tolist(),
             transferred_stand_landmarks_px=landmarks.tolist(),
             nearby_inlier_counts=support.tolist(),nearest_inlier_distance_px=nearest.tolist(),
             evidence_only=True,limitations='Local image correspondences, not a planar-room model. Transfer may be biased by parallax; unsupported/out-of-frame landmarks are not measurements.')
    rows.append(row)
    target_dir=dst/f'clip{i:02d}';target_dir.mkdir()
    np.savez(target_dir/'static_matches.npz',source_px=source,target_px=target,inliers=keep,errors_px=errors,homography=H)
    selected=[m for m,k in zip(matches,keep) if k]
    visualization=cv2.drawMatches(images[0],kp0,images[i-1],kp,selected[:100],None,flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(str(target_dir/'static_correspondences.png'),visualization)
    overlay=images[i-1].copy()
    for j,point in enumerate(landmarks):
        color=(0,255,0) if support[j]>=3 and nearest[j]<40 else (0,0,255)
        xy=tuple(np.round(point).astype(int));cv2.circle(overlay,xy,6,color,2)
        cv2.putText(overlay,str(j),xy,cv2.FONT_HERSHEY_SIMPLEX,.7,color,2)
    cv2.imwrite(str(target_dir/'transferred_stand_evidence.png'),overlay)
    print(json.dumps(row),flush=True)
report=dict(source_images={f'clip{i:02d}':hashlib.sha256((a.source/f'clip{i:02d}/source_start.png').read_bytes()).hexdigest() for i in range(1,7)},
            source_stand_landmarks_px=source_landmarks.tolist(),mask_scope='left 400 image columns',
            scene_modified=False,motion_modified=False,texture_projection_used=False,clips=rows)
(dst/'static_background_evidence.json').write_text(json.dumps(report,indent=2))
