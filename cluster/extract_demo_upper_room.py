"""Upper-room depth evidence in shared table-normalized coordinates.

Conservative semantic image regions are approximate annotations. Depth is a
monocular proposal, not metric ground truth. This script does not edit a scene.
"""
import argparse,json
from pathlib import Path
import cv2
import numpy as np

p=argparse.ArgumentParser();p.add_argument('depth',type=Path);p.add_argument('tables',type=Path);p.add_argument('assemblies',type=Path);p.add_argument('destination',type=Path);a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=False)
background=json.loads((Path.home()/'kevin/eval_videos/demo_reconstruction_v12_scene_background355/static_background_evidence.json').read_text())
rng=np.random.default_rng(12);reports=[]
polygons=dict(ceiling=[[0,0],[410,0],[155,78],[0,78]],
              rear_wall=[[285,105],[445,72],[460,176],[300,185]],
              right_wall=[[800,0],[1219,0],[1219,85],[800,115]])
for clip in range(1,7):
    name=f'clip{clip:02d}';target=a.destination/name;target.mkdir()
    receipt=json.loads((a.depth/name/'receipt.json').read_text());table=json.loads((a.tables/name/'parametric_table_evidence.json').read_text());assembly=json.loads((a.assemblies/name/'parametric_assemblies.json').read_text())
    if receipt['source_sha256']!=background['source_images'][name] or receipt['source_sha256']!=assembly['source_sha256']:raise ValueError('Source mismatch')
    image=cv2.imread(str(a.depth/name/'source.png'));h,w=image.shape[:2];data=np.load(a.depth/name/'depth_evidence.npz');cam=assembly['camera'];R=np.array(cam['camera_to_world_rotation']);C=np.array(cam['position']);scale=assembly['table']['width']/1.525
    world=(data['points']@R.T*(assembly['table']['width']/table['width_relative'])+C)/scale
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV);valid=data['mask']&np.isfinite(world).all(-1)&(hsv[...,1]<100)&(hsv[...,2]>105)
    H=np.eye(3) if clip==1 else np.array(next(x for x in background['clips'] if x['clip']==clip)['homography'])
    overlay=image.copy();result={}
    for index,(kind,polygon) in enumerate(polygons.items()):
        mask=np.zeros((h,w),np.uint8);cv2.fillPoly(mask,[np.array(polygon,np.int32)],255);mask=cv2.warpPerspective(mask,H,(w,h),flags=cv2.INTER_NEAREST);selected=valid&(mask>0)
        pixels=np.column_stack(np.where(selected));points=world[selected]
        if len(points)>6000:
            chosen=rng.choice(len(points),6000,replace=False);points=points[chosen];pixels=pixels[chosen]
        if len(points)<50:
            result[kind]=dict(available=False,points=len(points));continue
        best=None
        for _ in range(250):
            if kind=='ceiling':
                normal=np.array([0.,0.,1.]);offset=float(points[rng.integers(len(points)),2])
            else:
                pair=points[rng.choice(len(points),2,replace=False),:2];edge=pair[1]-pair[0]
                if np.linalg.norm(edge)<.05:continue
                normal=np.r_[[-edge[1],edge[0]],0.];normal/=np.linalg.norm(normal);offset=float(points[rng.integers(len(points))]@normal)
            hit=np.abs(points@normal-offset)<.06
            if best is None or hit.sum()>best[0].sum():best=(hit,normal,offset)
        hit,normal,offset=best
        offset=float(np.median(points[hit]@normal))
        if kind!='ceiling':
            q=points[hit,:2]-points[hit,:2].mean(0);_,v=np.linalg.eigh(q.T@q);normal=np.r_[v[:,0],0.];offset=float(np.median(points[hit]@normal))
        if normal[np.abs(normal).argmax()]<0:normal=-normal;offset=-offset
        error=np.abs(points@normal-offset);hit=error<.06
        result[kind]=dict(available=True,normal=normal.tolist(),offset=offset,inlier_fraction=float(hit.mean()),points=len(points),median_inlier_error_m=float(np.median(error[hit])),
            bounds=np.quantile(points[hit],[.01,.99],axis=0).tolist(),median_observed_srgb=(np.median(image[pixels[hit,0],pixels[hit,1]],axis=0)[::-1]/255).tolist())
        overlay[pixels[hit,0],pixels[hit,1]]=[(0,200,255),(255,180,0),(200,0,255)][index]
    report=dict(clip=clip,source_sha256=receipt['source_sha256'],regions=result,source_polygons=polygons,
        limitations=['Image regions are approximate agent annotations','Homography extrapolation beyond left background is uncertain','Monocular depth and table category scale are not measured geometry','No scene geometry changed'])
    (target/'upper_room_evidence.json').write_text(json.dumps(report,indent=2));cv2.imwrite(str(target/'upper_room_overlay.png'),overlay);reports.append(report);print('UPPER_ROOM',name,result,flush=True)
(a.destination/'upper_room_summary.json').write_text(json.dumps(reports,indent=2))
