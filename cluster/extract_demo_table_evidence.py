"""Provisional color/contour tabletop evidence, never ground-truth segmentation."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

def refine_white_edges(image, hsv, polygon):
    """Fit three visible painted borders near the color-hull initialization."""
    h,w = image.shape[:2]
    near = polygon[np.argmin(polygon[:,0])].astype(float)
    far = polygon[np.argmin(polygon[:,1])].astype(float)
    right = polygon[polygon[:,0]>w-8]
    if len(right)<2:
        return dict(complete=False,reason='No pair of crop-edge intersections')
    front_exit = right[np.argmax(right[:,1])].astype(float)
    back_exit = right[np.argmin(right[:,1])].astype(float)
    white = cv2.inRange(hsv,np.array([0,0,150]),np.array([179,65,255]))
    edges = cv2.Canny(image,60,160)
    edges = cv2.bitwise_and(edges,cv2.dilate(white,np.ones((3,3),np.uint8)))
    segments = cv2.HoughLinesP(edges,1,np.pi/1800,45,minLineLength=80,maxLineGap=25)
    if segments is None:
        return dict(complete=False,reason='No supported white-border lines')
    fitted = []
    for name,a,b in [('front',near,front_exit),('left',near,far),('back',far,back_exit)]:
        v = b-a;v /= np.linalg.norm(v)
        n = np.array([-v[1],v[0]])
        candidates = []
        for raw in segments[:,0]:
            s,e = raw.reshape(2,2).astype(float)
            length = np.linalg.norm(e-s)
            angle = np.arccos(np.clip(abs(np.dot((e-s)/length,v)),0,1))
            distance = abs(np.dot((s+e)/2-a,n))
            along = np.dot((s+e)/2-a,v)
            if angle<np.deg2rad(12) and distance<25 and -40<along<np.linalg.norm(b-a)+40:
                candidates.append((length-2*distance-80*angle,s,e,length,distance))
        if not candidates:
            return dict(complete=False,reason='No supported '+name+' border')
        _,s,e,length,distance = max(candidates,key=lambda x:x[0])
        direction = e-s
        normal = np.array([-direction[1],direction[0]])/np.linalg.norm(direction)
        fitted.append(dict(name=name,segment=[s.tolist(),e.tolist()],normal=normal.tolist(),
                           offset=float(np.dot(normal,s)),support_length_px=float(length),
                           distance_from_color_initialization_px=float(distance)))
    def intersection(a,b):
        return np.linalg.solve(np.array([a['normal'],b['normal']]),[a['offset'],b['offset']])
    front,left,back = fitted
    crop = dict(normal=[1,0],offset=w-1)
    refined = np.array([intersection(front,left),intersection(left,back),intersection(back,crop),intersection(front,crop)])
    if not np.isfinite(refined).all() or np.any(refined[:,1]<0) or np.any(refined[:,1]>=h):
        return dict(complete=False,reason='Invalid border intersection',lines=fitted)
    return dict(complete=True,polygon_px=refined.tolist(),lines=fitted,
                provenance='White-border Canny/Hough segments near provisional color hull; intersections extrapolate corners')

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
    refined = refine_white_edges(image,hsv,polygon)
    if refined['complete']:
        cv2.polylines(overlay,[np.round(refined['polygon_px']).astype(np.int32)],True,(255,255,0),2,cv2.LINE_AA)
    cv2.putText(overlay,f'clip{clip:02d}: yellow=color; cyan=border fit',(20,35),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2)
    cv2.imwrite(str(target/'overlay.png'),overlay)
    rows.append(dict(clip=clip,source=str(src),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                     polygon_px=polygon.tolist(),border_refinement=refined,image_fraction=fraction,component_pixels=int(stats[selected,cv2.CC_STAT_AREA]),
                     filled_pixels=int((filled>0).sum()),provenance='HSV right-border connected component plus convex hull',
                     limitations='Approximate tabletop only; excludes apron/legs. Hull fills occluders and is not a visibility mask or ground truth.'))
    panels.append(cv2.resize(overlay,(610,480)))
cv2.imwrite(str(dst/'six_clip_tabletop_evidence.png'),np.vstack([np.hstack(panels[i:i+2]) for i in range(0,6,2)]))
(dst/'tabletop_evidence.json').write_text(json.dumps(dict(scene_modified=False,motion_modified=False,clips=rows),indent=2))
print(json.dumps(rows),flush=True)
