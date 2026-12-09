"""Parametric floor, mat outline and curtain-plane candidates from depth evidence.

Color/depth proposals are explicitly uncertain, not semantic ground truth. Hidden
room extents are completion priors; surfaces use intrinsic material coordinates.
"""
import argparse,json
from pathlib import Path
import cv2
import numpy as np

p=argparse.ArgumentParser();p.add_argument('depth',type=Path);p.add_argument('tables',type=Path);p.add_argument('assemblies',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
a.destination.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(12);rows=[]
annotations=json.loads(Path(__file__).with_name('demo_v12_annotations.json').read_text())
background=json.loads((Path.home()/'kevin/eval_videos/demo_reconstruction_v12_scene_background355/static_background_evidence.json').read_text())
for clip in range(1,7):
    name=f'clip{clip:02d}';target=a.destination/name;target.mkdir()
    evidence=json.loads((a.depth/name/'receipt.json').read_text());assembly=json.loads((a.assemblies/name/'parametric_assemblies.json').read_text());table=json.loads((a.tables/name/'parametric_table_evidence.json').read_text())
    if evidence['source_sha256']!=assembly['source_sha256']:raise ValueError('Source mismatch')
    image=cv2.imread(str(a.depth/name/'source.png'));h,w=image.shape[:2];d=np.load(a.depth/name/'depth_evidence.npz')
    if background['source_images'][name]!=evidence['source_sha256']:raise ValueError('Foreground transfer source mismatch')
    # A dark robot/mast is not curtain fabric. The third old depth plane was
    # supported mainly by these foreground objects. Exclude their conservative
    # source-image outlines before fitting background planes.
    foreground=np.zeros((h,w),np.uint8)
    for item in annotations.get('foreground_objects',[]):
        cv2.fillPoly(foreground,[np.array(item['polygon'],np.int32)],255)
    cv2.fillPoly(foreground,[np.array([[185,245],[355,245],[375,745],[185,745]],np.int32)],255)
    for stroke in annotations['mobile_stand']['mask_strokes']:
        cv2.polylines(foreground,[np.array(stroke['points'],np.int32)],False,255,stroke['width']+16)
    for proposal in annotations['sam3d_objects']:
        if proposal['name']=='rear_storage_crate':
            for polygon in proposal['polygons']:cv2.fillPoly(foreground,[np.array(polygon,np.int32)],255)
    if clip!=1:
        row=next(r for r in background['clips'] if r['clip']==clip)
        foreground=cv2.warpPerspective(foreground,np.array(row['homography']),(w,h),flags=cv2.INTER_NEAREST)
    foreground=cv2.dilate(foreground,np.ones((9,9),np.uint8))
    camera=assembly['camera'];R=np.array(camera['camera_to_world_rotation']);C=np.array(camera['position']);K=np.array(camera['intrinsics'])
    scale=assembly['table']['width']/1.525;depth_scale=assembly['table']['width']/table['width_relative']
    world=d['points']@R.T*depth_scale+C;valid=d['mask']&np.isfinite(world).all(-1);hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV);yy,xx=np.indices((h,w))
    floor=valid&(abs(world[...,2])<.09*scale)&(yy>h*.5)
    floor_points=world[floor]
    if len(floor_points)<100:raise ValueError('No floor evidence')
    lo,hi=np.quantile(floor_points[:,:2],[.01,.99],axis=0)
    floor_bounds=np.array([lo-2*scale,hi+2*scale])
    mats=floor&(hsv[...,2]<160)&(hsv[...,1]<85)
    matmask=cv2.morphologyEx(mats.astype(np.uint8)*255,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    contours,_=cv2.findContours(matmask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    polygon=[]
    if contours:
        contour=max(contours,key=cv2.contourArea);outline=cv2.approxPolyDP(contour,5,True)[:,0]
        for pixel in outline:
            ray=R@np.linalg.solve(K,np.r_[pixel,1.]);point=C+ray*(-C[2]/ray[2]);polygon.append(point.tolist())
    # Include the nearer side curtain as well as the rear curtain. A very far
    # quantile previously excluded the right-hand return of the room.
    far_depth=np.quantile(d['depth'][valid],.45)
    cloth=valid&(hsv[...,2]<130)&(hsv[...,1]<110)&(yy<h*.72)&(world[...,2]>.15*scale)&(d['depth']>far_depth)
    excluded_cloth_pixels=int((cloth&(foreground>0)).sum())
    cloth&=foreground==0
    pixels=np.column_stack(np.where(cloth));points=world[cloth]
    if len(points)>16000:
        chosen=rng.choice(len(points),16000,replace=False);pixels=pixels[chosen];points=points[chosen]
    remaining=np.ones(len(points),bool);planes=[];overlay=image.copy()
    for index in range(3):
        available=np.where(remaining)[0]
        if len(available)<250:break
        best=None
        for _ in range(300):
            sample=points[rng.choice(available,2,replace=False),:2];edge=sample[1]-sample[0];length=np.linalg.norm(edge)
            if length<.1*scale:continue
            n=np.array([-edge[1],edge[0]])/length;offset=n@sample[0];inliers=remaining&(np.abs(points[:,:2]@n-offset)<.045*scale)
            if best is None or inliers.sum()>best.sum():best=inliers
        if best is None or best.sum()<250:break
        center=points[best,:2].mean(0);q=points[best,:2]-center;_,vectors=np.linalg.eigh(q.T@q);axis=vectors[:,1];n=np.array([-axis[1],axis[0]])
        distance=(points[best,:2]-center)@axis;low,high=np.quantile(distance,[.01,.99]);bottom=0.;top=float(np.quantile(points[best,2],.99))
        ends=np.array([center+axis*low,center+axis*high]);corners=np.array([[*ends[0],bottom],[*ends[1],bottom],[*ends[1],top],[*ends[0],top]])
        color=np.median(image[pixels[best,0],pixels[best,1]],axis=0)[::-1]/255
        planes.append(dict(name=f'curtain_{index}',shape='vertical_parametric_cloth',corners=corners.tolist(),
            fold_amplitude_m=.012*scale,fold_pitch_m=.16*scale,material=dict(basecolor_rgb=color.tolist(),roughness=.95,metallic=0.,mapping='surface-local metric UV; no source-camera projection'),
            support=dict(type='top_rail_with_posts',foot_z=0.,top_z=top),
            evidence_pixels=int(best.sum()),plane_median_abs_error_m=float(np.median(abs((points[best,:2]-center)@n))),
            hidden_completion='Extend cloth to floor and support it from a top rail/posts; rail/post dimensions inferred'))
        color_bgr=[(30,180,240),(240,180,30),(180,30,240)][index];overlay[pixels[best,0],pixels[best,1]]=color_bgr
        remaining[best]=False
    # People and equipment occlude the floor; their outlines must not become
    # cut-outs in the mat. Complete a rectangular mat in the ground plane.
    mat_corners=[];mat_parameters=None
    if len(polygon)>=3:
        rect=cv2.minAreaRect(np.ascontiguousarray(np.array(polygon,dtype=np.float32)[:,:2]))
        mat_corners=np.column_stack([cv2.boxPoints(rect),np.full(4,.003*scale)]).tolist()
        mat_parameters=dict(center_xy=list(rect[0]),size_xy=list(rect[1]),yaw_degrees=rect[2])
    report=dict(candidate_only=True,source_sha256=evidence['source_sha256'],camera=camera,
        floor=dict(shape='rectangle',xy_bounds=floor_bounds.tolist(),z=0.,extent_provenance='Visible floor bounds extended 2 scaled metres for unseen space',material=dict(basecolor_rgb=[.65,.63,.57],roughness=.9)),
        rubber_mat=dict(shape='rectangle',parameters=mat_parameters,corners=mat_corners,observed_contour=polygon,thickness_m=.003*scale,
            material=dict(basecolor_rgb=(np.median(image[mats],axis=0)[::-1]/255).tolist() if mats.any() else [.2,.2,.2],roughness=.97),
            provenance='Rectangular completion of dark floor support; observed contour retained as uncertain evidence, no body-shaped cutouts'),
        curtains=planes,foreground_exclusion=dict(pixels=excluded_cloth_pixels,
            provenance='Conservative clip01 background G1 polygon, hoist strokes, crate and elevated-equipment outlines, transferred by static-background homography',
            limitation='Approximate annotations; does not guarantee all foreground pixels removed'),
        limitations=['Color/depth masks can misclassify objects','Hidden extents and supports are inferred','Walls, ceiling, lighting, equipment and motion alignment remain incomplete'])
    (target/'room_planes.json').write_text(json.dumps(report,indent=2));cv2.imwrite(str(target/'depth_support_overlay.png'),overlay)
    cv2.imwrite(str(target/'foreground_exclusion.png'),foreground)
    rows.append(dict(clip=clip,curtain_planes=len(planes),floor_pixels=int(floor.sum()),mat_vertices=len(polygon)));print('ROOM_PLANES',rows[-1],flush=True)
(a.destination/'room_planes_summary.json').write_text(json.dumps(dict(clips=rows,candidate_only=True),indent=2))
