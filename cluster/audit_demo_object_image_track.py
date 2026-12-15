"""Compare registered object projections with uncertain source-video box tracks.

This audits motion/placement only. Boxes are optical-flow proposals, not exact
segmentation or ground truth, and can include contents absent from the geometry.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import mujoco
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('replay','tracking','destination'):p.add_argument(name,type=Path)
    a=p.parse_args();paths=[a.replay/'replay.npz',a.replay/'replay_receipt.json',a.tracking]
    hashes={str(x.resolve()):hashlib.sha256(x.read_bytes()).hexdigest() for x in paths}
    meta=json.loads(paths[1].read_text());track=json.loads(a.tracking.read_text());arrays=np.load(paths[0])
    assert meta['complete'] and not meta['motion_modified']
    camera=meta['camera'];R=np.asarray(camera['camera_to_world_rotation']);C=np.asarray(camera['position']);K=np.asarray(camera['intrinsics'])
    corners=np.array(list(itertools.product([-1,1],repeat=3)))
    geometry=[]
    for index,row in enumerate(meta['geometry']):
        if not row['object_geometry']:continue
        typ=row['type'];size=np.array(row['size'])
        if typ==mujoco.mjtGeom.mjGEOM_MESH:v=arrays[f"geom_{row['id']}_vertices"]
        elif typ==mujoco.mjtGeom.mjGEOM_BOX:v=corners*size
        elif typ==mujoco.mjtGeom.mjGEOM_CYLINDER:
            theta=np.arange(128)*2*np.pi/128
            v=np.concatenate([np.c_[size[0]*np.cos(theta),size[0]*np.sin(theta),np.full(128,z)] for z in [-size[1],size[1]]])
        else:raise ValueError(f'Unsupported object primitive {typ}')
        geometry.append((index,v))
    assert geometry
    positions=arrays['positions'];rotations=arrays['rotations']
    n=len(positions);assert n==len(track['boxes_xywh'])==meta['frames']
    rows=[]
    for f in range(n):
        world=np.concatenate([v@rotations[f,i].T+positions[f,i] for i,v in geometry])
        points=(world-C)@R
        if np.any(points[:,2]<=0):raise ValueError('Object behind source camera')
        pixels=points@K.T;pixels=pixels[:,:2]/pixels[:,2:]
        lo=pixels.min(0);hi=pixels.max(0);x,y,w,h=track['boxes_xywh'][f];obslo=np.array([x,y]);obshi=obslo+[w,h]
        overlap=np.maximum(0,np.minimum(hi,obshi)-np.maximum(lo,obslo));intersection=float(np.prod(overlap))
        union=float(np.prod(hi-lo)+w*h-intersection)
        rows.append(dict(frame=f,time_s=f/meta['fps'],projected_xywh=np.r_[lo,hi-lo].tolist(),observed_xywh=[x,y,w,h],confidence=float(track['confidence'][f]),bbox_iou=intersection/union,center_error_px=float(np.linalg.norm((lo+hi-obslo-obshi)/2))))
    reliable=[r for r in rows if r['confidence']>=.5]
    for x in paths:assert hashlib.sha256(x.read_bytes()).hexdigest()==hashes[str(x.resolve())]
    a.destination.mkdir(parents=True,exist_ok=False)
    report=dict(complete=True,motion_modified=False,frames=n,input_sha256=hashes,tracking_method=track.get('method'),reliable_frames=len(reliable),mean_bbox_iou=float(np.mean([r['bbox_iou'] for r in reliable])) if reliable else None,median_center_error_px=float(np.median([r['center_error_px'] for r in reliable])) if reliable else None,worst_reliable_frames=sorted(reliable,key=lambda r:-r['center_error_px'])[:8],limitations=['Optical-flow boxes are uncertain and can drift.','Bounding-box IoU is not silhouette/mask IoU.','Cylinder outline sampled at128 angles; all compiled visual mesh vertices projected.','Crate contents can change observed bounds; inspect source imagery.'])
    (a.destination/'object_image_track.json').write_text(json.dumps(report,indent=2))
    (a.destination/'object_image_samples.json').write_text(json.dumps(rows))
    print(json.dumps({k:report[k] for k in ['complete','frames','reliable_frames','mean_bbox_iou','median_center_error_px']}))
    print('SECONDS',json.dumps([r for r in rows if r['frame']%round(meta['fps'])==0]))


if __name__=='__main__':main()
