"""Fit existing ridge directions to supported shading edges, not baked textures.

Edge correspondence is only a proxy. All results require rerendered comparisons
and clearance checks; amplitude, width, supports and hidden extents stay fixed.
"""
import argparse, copy, hashlib, json
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('rooms','evidence','destination'):p.add_argument(key,type=Path)
    a=p.parse_args();cv2.setNumThreads(1)
    source=a.rooms/'clip01/room_planes.json';room=json.loads(source.read_text())
    cloth=next(c for c in room['curtains'] if c['name']=='curtain_shared_0')
    original=np.array([[r['top_u'],r['bottom_u']] for r in cloth['drape']['ridges']])
    report=json.loads((a.evidence/'summary.json').read_text())
    for path,expected in report['input_sha256'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected
    def fields(split):
        folder=a.evidence/'curtain_shared_0'/split
        edges=cv2.imread(str(folder/'observed_edges.png'),0)>0
        support=np.load(folder/'surface_evidence.npz')['support']
        assert edges.any()
        distance=cv2.distanceTransform((~edges).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        outside=cv2.distanceTransform((~support).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        return distance,outside,support
    fit,outside,support=fields('fit');height,width=fit.shape
    v=np.linspace(.08,.95,60);samples=[]
    for top,bottom in original:
        x=(top*v+bottom*(1-v))*width;y=(1-v)*(height-1)
        usable=map_coordinates(support.astype(float),[y,x],order=0,mode='constant')>.5
        samples.append(v[usable])
    def evaluate(parameters,field):
        return [map_coordinates(field,[(1-vv)*(height-1),(top*vv+bottom*(1-vv))*width],order=1,mode='nearest') for (top,bottom),vv in zip(parameters,samples)]
    def residual(flat):
        x=flat.reshape(original.shape)
        edge=np.concatenate(evaluate(x,fit));unsupported=np.concatenate(evaluate(x,outside))
        u=x[:,0,None]*v+x[:,1,None]*(1-v)
        separation=np.maximum(.025-np.diff(u,axis=0),0)
        return np.r_[edge,unsupported*3,(x-original).ravel()*width*.15,separation.ravel()*width*3]
    result=least_squares(residual,original.ravel(),bounds=(np.maximum(original-.15,0).ravel(),np.minimum(original+.15,1).ravel()),diff_step=1e-3,max_nfev=150)
    fitted=result.x.reshape(original.shape)
    for i,vv in enumerate(samples):
        if len(vv)<8:fitted[i]=original[i]
    measurements=[]
    for split in ('fit','heldout'):
        field,_,valid=fields(split)
        before=evaluate(original,field);after=evaluate(fitted,field)
        masks=evaluate(original,valid.astype(float))
        measurements.append(dict(split=split,ridges=[dict(samples=int((m>.95).sum()),before_px=float(b[m>.95].mean()) if (m>.95).any() else None,after_px=float(c[m>.95].mean()) if (m>.95).any() else None) for b,c,m in zip(before,after,masks)]))
    a.destination.mkdir(parents=True,exist_ok=False);updates=[]
    for clip in range(1,7):
        name=f'clip{clip:02d}';path=a.rooms/name/'room_planes.json';original_room=json.loads(path.read_text());new=copy.deepcopy(original_room)
        target_cloth=next(c for c in new['curtains'] if c['name']=='curtain_shared_0')
        assert np.array_equal([[r['top_u'],r['bottom_u']] for r in target_cloth['drape']['ridges']],original)
        for ridge,(top,bottom) in zip(target_cloth['drape']['ridges'],fitted):ridge.update(top_u=float(top),bottom_u=float(bottom))
        new['cloth_ridge_candidate']=dict(fit_clips=[1,2,3,4],held_out_clips=[5,6],evidence=str(a.evidence),candidate_only=True,material_camera_motion_unchanged=True)
        target=a.destination/name;target.mkdir();(target/'room_planes.json').write_text(json.dumps(new,indent=2));updates.append(dict(clip=clip,source=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    receipt=dict(candidate_only=True,solver_success=bool(result.success),original=original.tolist(),fitted=fitted.tolist(),measurements=measurements,updates=updates,
                 limitations=['Shading edges are not proven ridge centers','Unchanged fold amplitude is inferred, not recovered depth','Must rerender and audit physical clearance'])
    (a.destination/'ridge_fit.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
