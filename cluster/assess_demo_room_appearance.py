"""Quantify source-view cloth appearance on traced extraction support pixels.

Measurements are restricted to observed cloth support, not whole-scene fidelity
or policy-transfer quality. Missing renders remain explicitly incomplete.
"""
import argparse,json
from pathlib import Path
import cv2
import numpy as np

p=argparse.ArgumentParser();p.add_argument('sources',type=Path);p.add_argument('masks',type=Path);p.add_argument('renders',type=Path);p.add_argument('destination',type=Path);a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=False)
rows=[]
colors=np.array([[30,180,240],[240,180,30],[180,30,240]],np.uint8)
def linear(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
for clip in range(1,7):
    name=f'clip{clip:02d}';render_path=a.renders/name/'source_view.png';receipt_path=a.renders/name/'render_receipt.json'
    if not render_path.exists() or not receipt_path.exists():
        rows.append(dict(clip=clip,complete=False,reason='Render receipt or source view pending'));continue
    source_receipt=json.loads((a.sources/name/'receipt.json').read_text());receipt=json.loads(receipt_path.read_text());mask_receipt=json.loads((a.masks/name/'room_planes.json').read_text())
    if not source_receipt['source_sha256']==receipt['source_sha256']==mask_receipt['source_sha256']:raise ValueError('Source provenance mismatch')
    source=cv2.imread(str(a.sources/name/'source.png'));overlay=cv2.imread(str(a.masks/name/'depth_support_overlay.png'));render=cv2.imread(str(render_path))
    if source is None or overlay is None or render is None:raise ValueError('Unreadable image')
    # The overlay uses exact diagnostic colors only at sampled inlier pixels.
    support=np.any(np.all(overlay[:,:,None,:]==colors[None,None,:,:],axis=-1),axis=-1)&np.any(overlay!=source,axis=-1)
    y,x=np.where(support);rx=np.minimum((x*render.shape[1]/source.shape[1]).astype(int),render.shape[1]-1);ry=np.minimum((y*render.shape[0]/source.shape[0]).astype(int),render.shape[0]-1)
    if len(x)<500:raise ValueError('Insufficient cloth support')
    observed=source[y,x,::-1]/255.;predicted=render[ry,rx,::-1]/255.;error=np.abs(observed-predicted)
    med_source=np.median(observed,axis=0);med_render=np.median(predicted,axis=0)
    row=dict(clip=clip,complete=True,support_pixels=len(x),source_sha256=receipt['source_sha256'],
        mean_absolute_srgb_error=float(error.mean()),median_absolute_srgb_error=float(np.median(error)),
        observed_median_srgb=med_source.tolist(),rendered_median_srgb=med_render.tolist(),
        estimated_linear_color_multiplier=(linear(med_source)/np.maximum(linear(med_render),1e-5)).tolist(),
        limitations=['Support pixels inherit approximate cloth masks and camera alignment','Color multiplier is a diagnostic estimate under current lighting and view transform, not measured reflectance','No task-success or sim-to-real claim'])
    rows.append(row);target=a.destination/name;target.mkdir();(target/'appearance_metrics.json').write_text(json.dumps(row,indent=2))
    heat=np.zeros(source.shape[:2],np.uint8);heat[y,x]=np.clip(error.mean(-1)*255,0,255).astype(np.uint8)
    cv2.imwrite(str(target/'cloth_error.png'),cv2.applyColorMap(heat,cv2.COLORMAP_INFERNO))
    print('CLOTH_APPEARANCE',name,row['mean_absolute_srgb_error'],flush=True)
(a.destination/'appearance_summary.json').write_text(json.dumps(dict(complete=all(x['complete'] for x in rows),clips=rows,scene_modified=False),indent=2))
