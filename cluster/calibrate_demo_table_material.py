"""Shared intrinsic tabletop color from stable interior pixels; clips5/6 held out."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
for name in ['sources','assemblies','renders','destination']:p.add_argument(name,type=Path)
a=p.parse_args();cv2.setNumThreads(1)
def linear(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
rows=[]
for clip in range(1,5):
    name=f'clip{clip:02d}';src=a.sources/name;render=a.renders/name
    assembly=json.loads((a.assemblies/name/'parametric_assemblies.json').read_text())
    receipt=json.loads((render/'render_receipt.json').read_text())
    assert hashlib.sha256((src/'source_start.png').read_bytes()).hexdigest()==receipt['source_sha256']==assembly['source_sha256']
    predicted=cv2.imread(str(render/'source_view.png'))
    observed=cv2.imread(str(src/'observed_background.png'))
    valid=cv2.imread(str(src/'background_valid.png'),0)
    assert all(x is not None for x in [predicted,observed,valid])
    height,width=predicted.shape[:2]
    observed=cv2.resize(observed,(width,height),interpolation=cv2.INTER_AREA)[...,::-1]/255.
    valid=cv2.resize((valid>0).astype(np.float32),(width,height),interpolation=cv2.INTER_AREA)>.99999
    predicted=predicted[...,::-1]/255.
    table=assembly['table'];cam=assembly['camera'];length=table['length'];w=table['width'];z=table['height']
    corners=np.array([[-length/2,-w/2,z],[length/2,-w/2,z],[length/2,w/2,z],[-length/2,w/2,z]])
    xyz=(corners-np.array(cam['position']))@np.array(cam['camera_to_world_rotation'])
    pixels=xyz@np.array(cam['intrinsics']).T;pixels=pixels[:,:2]/pixels[:,2:]
    pixels*=np.array([width/1220,height/960])
    mask=np.zeros((height,width),np.uint8);cv2.fillConvexPoly(mask,np.round(pixels).astype(np.int32),255)
    mask=cv2.erode(mask,np.ones((15,15),np.uint8))>0
    valid &= mask
    for image in [observed,predicted]:
        valid &= (image[...,2]>image[...,0]*1.08)&(image[...,2]>image[...,1])&(image.min(-1)>.08)
    if valid.sum()<500:raise ValueError(f'Insufficient stable blue tabletop support in {name}: {valid.sum()}')
    ratio=np.median(linear(observed[valid])/np.maximum(linear(predicted[valid]),.001),axis=0)
    rows.append(dict(clip=clip,pixels=int(valid.sum()),linear_multiplier=ratio.tolist(),
        input_sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in [src/'observed_background.png',src/'background_valid.png',render/'source_view.png',a.assemblies/name/'parametric_assemblies.json']}))
multiplier=np.clip(np.median([r['linear_multiplier'] for r in rows],axis=0),.1,3.)
a.destination.mkdir(parents=True,exist_ok=False)
for clip in range(1,7):
    name=f'clip{clip:02d}';assembly=json.loads((a.assemblies/name/'parametric_assemblies.json').read_text())
    previous=assembly['table'].get('material',{})
    old=np.array(previous.get('basecolor_linear',[.035,.13,.27]) if isinstance(previous,dict) else [.035,.13,.27])
    assembly['table']['material']=dict(basecolor_linear=np.clip(old*multiplier,0,1).tolist(),roughness=.45,
        provenance='Shared stable tabletop appearance fit on clips1-4, heldout5-6; not measured physical albedo')
    dst=a.destination/name;dst.mkdir();(dst/'parametric_assemblies.json').write_text(json.dumps(assembly,indent=2))
(a.destination/'table_material_receipt.json').write_text(json.dumps(dict(candidate_only=True,fit_clips=[1,2,3,4],held_out=[5,6],measurements=rows,multiplier=multiplier.tolist(),geometry_and_motion_unchanged=True,requires_rerendered_validation=True),indent=2))
print('TABLE_MATERIAL_FIT',multiplier.tolist(),flush=True)
