"""Fit an editable rectangular tabletop from source outlines and learned depth.

Produces camera-space parameters and evidence overlays only. No scene/motion
replacement: relative monocular scale and inferred hidden extent remain priors.
"""
import argparse,json
from pathlib import Path
import cv2
import numpy as np

p=argparse.ArgumentParser();p.add_argument('depth',type=Path);p.add_argument('evidence',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
a.destination.mkdir(parents=True,exist_ok=False)
rows=[];rng=np.random.default_rng(12)
for row in json.loads(a.evidence.read_text())['clips']:
    clip=row['clip'];folder=a.depth/f'clip{clip:02d}';meta=json.loads((folder/'receipt.json').read_text())
    if meta['source_sha256']!=row['source_sha256']:raise ValueError('Depth/outline image mismatch')
    d=np.load(folder/'depth_evidence.npz');image=cv2.imread(str(folder/'source.png'));K=np.array(meta['intrinsics_pixels']);polygon=np.array(row['border_refinement']['polygon_px'])
    mask=np.zeros(image.shape[:2],np.uint8);cv2.fillPoly(mask,[np.round(polygon).astype(np.int32)],1);mask=cv2.erode(mask,np.ones((25,25),np.uint8))
    valid=(mask>0)&d['mask']&np.isfinite(d['points']).all(-1)
    points=d['points'][valid].astype(float)
    if len(points)<100:raise ValueError('Insufficient tabletop depth support')
    if len(points)>12000:points=points[rng.choice(len(points),12000,replace=False)]
    threshold=.008*np.median(points[:,2]);best=None
    for _ in range(250):
        x=points[rng.choice(len(points),3,replace=False)];n=np.cross(x[1]-x[0],x[2]-x[0]);length=np.linalg.norm(n)
        if length<1e-10:continue
        n/=length;offset=n@x[0];inliers=np.abs(points@n-offset)<threshold
        if best is None or inliers.sum()>best.sum():best=inliers
    inliers=best
    for _ in range(5):
        center=points[inliers].mean(0);q=points[inliers]-center;_,vectors=np.linalg.eigh(q.T@q);n=vectors[:,0]
        if n[1]>0:n=-n
        offset=n@center;inliers=np.abs(points@n-offset)<threshold
    def ray(pixel):return np.linalg.solve(K,np.r_[pixel,1.])
    def intersect(pixel):
        r=ray(pixel);return r*(offset/(n@r))
    near,far=map(intersect,polygon[:2]);width=np.linalg.norm(far-near);v=(far-near)/width;u=np.cross(v,n);u/=np.linalg.norm(u)
    def project(x):
        q=x@K.T;return q[...,:2]/q[...,2:]
    if project(near+u*.1)[0]<project(near)[0]:u=-u
    length=width*2.74/1.525
    corners=np.array([near,far,far+u*length,near+u*length]);pixels=project(corners)
    def line_distance(x,start,end):
        delta=end-start;return float(abs(np.cross(delta,x-start))/np.linalg.norm(delta))
    residual=[line_distance(polygon[2],pixels[1],pixels[2]),line_distance(polygon[3],pixels[0],pixels[3])]
    result=dict(clip=clip,source_sha256=row['source_sha256'],normal_camera=n.tolist(),plane_offset_relative=float(offset),
                center_camera_relative=corners.mean(0).tolist(),width_axis_camera=v.tolist(),length_axis_camera=u.tolist(),
                width_relative=float(width),length_relative=float(length),corners_camera_relative=corners.tolist(),
                projected_corners_px=pixels.tolist(),border_exit_errors_px=residual,
                depth_inlier_fraction=float(inliers.mean()),depth_plane_median_abs_error_relative=float(np.median(np.abs(points@n-offset))),
                inferred_hidden_extent='2.74/1.525 category aspect prior; exact table model and physical scale unmeasured',
                adopted_into_scene=False)
    # Separate floor check: use low-saturation visible lower-left pixels and a
    # plane constrained near the independently fitted tabletop normal. This is
    # imperfect evidence, not a semantic segmentation or a floor guarantee.
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV);yy,xx=np.indices(mask.shape)
    floor_mask=(yy>image.shape[0]*.72)&(xx<image.shape[1]*.55)&(hsv[...,1]<60)&(hsv[...,2]>35)&(hsv[...,2]<190)&d['mask']&np.isfinite(d['points']).all(-1)
    floor_points=d['points'][floor_mask].astype(float)
    if len(floor_points)>12000:floor_points=floor_points[rng.choice(len(floor_points),12000,replace=False)]
    best_floor=None
    if len(floor_points)>=100:
        for _ in range(300):
            sample=floor_points[rng.choice(len(floor_points),3,replace=False)];fn=np.cross(sample[1]-sample[0],sample[2]-sample[0]);norm=np.linalg.norm(fn)
            if norm<1e-10:continue
            fn/=norm
            if fn@n<0:fn=-fn
            if fn@n<np.cos(np.deg2rad(15)):continue
            fd=fn@sample[0];fi=np.abs(floor_points@fn-fd)<threshold
            if best_floor is None or fi.sum()>best_floor.sum():best_floor=fi
        if best_floor is not None and best_floor.sum()>=100:
            center=floor_points[best_floor].mean(0);q=floor_points[best_floor]-center;_,vectors=np.linalg.eigh(q.T@q);fn=vectors[:,0]
            if fn@n<0:fn=-fn
            # Compare offsets along the common table normal, avoiding a fake
            # constant separation between two nonparallel fitted planes.
            projected_floor_offset=float(np.median(floor_points[best_floor]@n))
            result['floor_evidence']=dict(normal_camera=fn.tolist(),normal_difference_degrees=float(np.rad2deg(np.arccos(np.clip(fn@n,-1,1)))),
                projected_floor_offset_relative=projected_floor_offset,
                table_to_floor_height_relative=float(offset-projected_floor_offset),
                estimated_table_height_at_regulation_width_m=float((offset-projected_floor_offset)*1.525/width),
                inlier_fraction=float(best_floor.mean()),sample_count=len(floor_points),
                provenance='Lower-left low-saturation pixels; RANSAC within 15 degrees of table normal; not a semantic ground-truth mask')
    target=a.destination/f'clip{clip:02d}';target.mkdir()
    (target/'parametric_table_evidence.json').write_text(json.dumps(result,indent=2))
    for start,end in zip(pixels,np.roll(pixels,-1,axis=0)):
        cv2.line(image,tuple(np.round(start).astype(int)),tuple(np.round(end).astype(int)),(0,220,0),2)
    for point in polygon:cv2.circle(image,tuple(np.round(point).astype(int)),5,(0,0,255),-1)
    cv2.imwrite(str(target/'overlay.png'),image);rows.append(result)
    print('DEPTH_TABLE',clip,'border_exit_errors_px',residual,flush=True)
(a.destination/'depth_table_summary.json').write_text(json.dumps(dict(clips=rows,candidate_only=True),indent=2))
