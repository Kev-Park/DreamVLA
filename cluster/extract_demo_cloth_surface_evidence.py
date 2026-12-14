"""Rectify observed cloth shading into surface coordinates for shape fitting.

These are diagnostic maps, never camera-projected texture assets. Plane
intersection ignores current fold depth; source support and unseen pixels stay
explicit. Views 5–6 are withheld from the fitting aggregate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('rooms', 'sources', 'renders', 'pixel_audit', 'destination'):
        parser.add_argument(name, type=Path)
    a = parser.parse_args(); cv2.setNumThreads(1)
    a.destination.mkdir(parents=True, exist_ok=False)
    accum = {}; inputs = {}; view_rows = []
    width, height = 512, 256
    for clip in range(1, 7):
        name = f'clip{clip:02d}'
        paths = [a.rooms/name/'room_planes.json', a.sources/name/'observed_background.png',
                 a.sources/name/'background_valid.png', a.renders/name/'source_view.png',
                 a.pixel_audit/name/'predicted_object_ids.png', a.pixel_audit/name/'object_pixel_error.json']
        inputs.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
        room = json.loads(paths[0].read_text()); audit = json.loads(paths[5].read_text())
        for path, expected in audit['input_sha256'].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected
        audited_room_path = next(Path(p) for p in audit['input_sha256'] if Path(p).name == 'room_planes.json')
        audited_room = json.loads(audited_room_path.read_text())
        assert room['camera'] == audited_room['camera'] and room['curtains'] == audited_room['curtains'], 'Visibility labels require unchanged cloth and camera'
        source = cv2.imread(str(paths[1])); valid = cv2.imread(str(paths[2]), 0)
        render = cv2.imread(str(paths[3])); ids = cv2.imread(str(paths[4]), cv2.IMREAD_UNCHANGED)
        assert all(x is not None for x in (source, valid, render, ids))
        h, w = ids.shape
        source = cv2.resize(source, (w, h), interpolation=cv2.INTER_AREA)
        valid = cv2.resize((valid > 0).astype(float), (w, h), interpolation=cv2.INTER_AREA) >= .99999
        camera = room['camera']; K = np.asarray(camera['intrinsics']); R = np.asarray(camera['camera_to_world_rotation']); origin = np.asarray(camera['position'])
        yy, xx = np.indices((h, w)); rays = np.stack([((xx+.5)*1220/w-K[0,2])/K[0,0], ((yy+.5)*960/h-K[1,2])/K[1,1], np.ones((h,w))], -1) @ R.T
        for cloth in room['curtains']:
            label = next(int(k) for k,v in audit['object_ids'].items() if v == cloth['name'])
            mask = cv2.erode(((ids == label) & valid).astype(np.uint8), np.ones((7,7),np.uint8)) > 0
            corners = np.asarray(cloth['corners']); start=corners[0]; edge=corners[1]-start
            vertical=corners[3]-start; normal=np.cross(edge,vertical); normal/=np.linalg.norm(normal)
            denom=rays@normal
            distance=((start-origin)@normal)/np.where(abs(denom)>1e-8,denom,np.nan)
            points=origin+rays*distance[...,None]-start
            u=(points@edge)/(edge@edge); v=(points@vertical)/(vertical@vertical)
            mask &= (distance>0)&np.isfinite(u)&np.isfinite(v)&(u>=0)&(u<1)&(v>=0)&(v<1)
            x=np.floor(u[mask]*width).astype(int); y=np.floor((1-v[mask])*(height-1)).astype(int)
            key=(cloth['name'], 'heldout' if clip>=5 else 'fit')
            if key not in accum: accum[key]=[np.zeros((height,width)) for _ in range(3)]
            source_gray=cv2.cvtColor(source,cv2.COLOR_BGR2GRAY)/255.
            render_gray=cv2.cvtColor(render,cv2.COLOR_BGR2GRAY)/255.
            for target, values in zip(accum[key], (np.ones(len(x)),source_gray[mask],render_gray[mask])):
                np.add.at(target,(y,x),values)
            view_rows.append(dict(clip=clip,cloth=cloth['name'],supported_pixels=int(mask.sum())))
    rows=[]
    for (cloth, split),(count, observed, rendered) in accum.items():
        target=a.destination/cloth/split; target.mkdir(parents=True)
        observed=np.divide(observed,count,out=np.zeros_like(observed),where=count>0)
        rendered=np.divide(rendered,count,out=np.zeros_like(rendered),where=count>0)
        support=count>0
        # Smooth only supported samples; preserve unknown areas as unknown.
        weights=cv2.GaussianBlur(support.astype(float),(7,7),1.2)
        def smooth(image):
            return np.divide(cv2.GaussianBlur(image,(7,7),1.2),weights,out=np.zeros_like(image),where=weights>.05)
        observed=smooth(observed); rendered=smooth(rendered)
        support=weights>.95
        edge_support=cv2.erode(support.astype(np.uint8),np.ones((5,5),np.uint8))>0
        gradients=[]
        for image in (observed,rendered):
            gx=cv2.Sobel(image,cv2.CV_64F,1,0,ksize=3)/8
            gy=cv2.Sobel(image,cv2.CV_64F,0,1,ksize=3)/8
            gradients.append(np.hypot(gx,gy))
        # Sparse line proposals are evidence for a later parametric fit, not
        # automatically accepted folds or fabricated unseen geometry.
        # Dark cloth has low absolute contrast. Derive thresholds from supported
        # interior gradients instead of suppressing it with a bright-scene pair.
        raw=gradients[0][edge_support]*255*8
        low,high=np.maximum(np.percentile(raw,[70,90]),[1.,2.]) if len(raw) else (1.,2.)
        edges=cv2.Canny(np.uint8(np.clip(observed*255,0,255)),float(low),float(high),L2gradient=True)
        edges[~edge_support]=0
        lines=cv2.HoughLinesP(edges,1,np.pi/180,threshold=20,minLineLength=25,maxLineGap=5)
        proposals=[] if lines is None else [dict(uv_endpoints=[[float(x1/width),float(1-y1/(height-1))],[float(x2/width),float(1-y2/(height-1))]]) for x1,y1,x2,y2 in lines[:,0]]
        canvas=np.concatenate([observed,rendered,np.abs(observed-rendered)],axis=1)
        cv2.imwrite(str(target/'observed_rendered_error.png'),np.uint8(np.clip(canvas*255,0,255)))
        cv2.imwrite(str(target/'support.png'),support.astype(np.uint8)*255)
        cv2.imwrite(str(target/'observed_edges.png'),edges)
        np.savez(target/'surface_evidence.npz',observed=observed,rendered=rendered,support=support,count=count)
        row=dict(cloth=cloth,split=split,observed_fraction=float(support.mean()),
                 canny_thresholds=[float(low),float(high)],
                 observed_gradient=float(gradients[0][edge_support].mean()) if edge_support.any() else None,
                 rendered_gradient=float(gradients[1][edge_support].mean()) if edge_support.any() else None,
                 line_proposals=proposals)
        rows.append(row); (target/'evidence.json').write_text(json.dumps(row,indent=2))
    report=dict(complete=True,views=view_rows,surfaces=rows,input_sha256=inputs,scene_modified=False,
                limitations=['Predicted masks, not source semantic segmentation','Planar rectification ignores fold depth',
                             'Shading includes lighting and material variation; lines are not proven geometric folds',
                             'Unobserved regions remain unsupported; maps are not texture assets'])
    (a.destination/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps([{k:v for k,v in r.items() if k!='line_proposals'} for r in rows]),flush=True)


if __name__=='__main__':main()
