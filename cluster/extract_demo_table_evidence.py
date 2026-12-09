"""Provisional color/contour tabletop evidence, never ground-truth segmentation."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('source', type=Path)
p.add_argument('destination', type=Path)
a = p.parse_args()
dst = a.destination.resolve()
dst.mkdir(parents=True, exist_ok=False)
rows = []
panels = []
for clip in range(1,7):
    src = a.source/f'clip{clip:02d}'/'source_start.png'
    image = cv2.imread(str(src))
    if image is None:
        raise FileNotFoundError(src)
    hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    # Bright, moderately saturated tabletop blue. The broader first diagnostic
    # included the dark curtains and saturated bottle; retain it as rejected evidence.
    mask = cv2.inRange(hsv,np.array([90,40,130]),np.array([125,140,255]))
    count,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
    h,w = mask.shape
    candidates = [i for i in range(1,count) if stats[i,cv2.CC_STAT_LEFT]+stats[i,cv2.CC_STAT_WIDTH]>=w-2]
    if not candidates:
        raise ValueError(f'No tabletop-colored component reaches the right crop in clip{clip:02d}')
    selected = max(candidates,key=lambda i:stats[i,cv2.CC_STAT_AREA])
    component = (labels==selected).astype(np.uint8)*255
    contours,_ = cv2.findContours(component,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours,key=cv2.contourArea))
    filled = np.zeros_like(mask)
    cv2.fillConvexPoly(filled,hull,255)
    fraction = float((filled>0).mean())
    if not .04<fraction<.5:
        raise ValueError(f'Implausible tabletop mask area in clip{clip:02d}: {fraction}')
    polygon = cv2.approxPolyDP(hull,.006*cv2.arcLength(hull,True),True)[:,0,:]
    target = dst/f'clip{clip:02d}'
    target.mkdir()
    cv2.imwrite(str(target/'provisional_tabletop_mask.png'),filled)
    overlay = image.copy()
    cv2.polylines(overlay,[polygon],True,(0,255,255),2,cv2.LINE_AA)
    cv2.putText(overlay,f'clip{clip:02d}: provisional color hull',(20,35),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,255,255),2)
    cv2.imwrite(str(target/'overlay.png'),overlay)
    rows.append(dict(clip=clip,source=str(src),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                     polygon_px=polygon.tolist(),image_fraction=fraction,component_pixels=int(stats[selected,cv2.CC_STAT_AREA]),
                     filled_pixels=int((filled>0).sum()),provenance='HSV right-border connected component plus convex hull',
                     limitations='Approximate tabletop only; excludes apron/legs. Hull fills occluders and is not a visibility mask or ground truth.'))
    panels.append(cv2.resize(overlay,(610,480)))
cv2.imwrite(str(dst/'six_clip_tabletop_evidence.png'),np.vstack([np.hstack(panels[i:i+2]) for i in range(0,6,2)]))
(dst/'tabletop_evidence.json').write_text(json.dumps(dict(scene_modified=False,motion_modified=False,clips=rows),indent=2))
print(json.dumps(rows),flush=True)
