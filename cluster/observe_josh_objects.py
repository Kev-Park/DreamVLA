"""Link SAM3 instance masks to per-keyframe JOSH surfaces and the edited room camera.

Run in motion_josh. Inputs are read-only. Retain rejected records as well as
source pixel locations and unscaled JOSH depths so every decision is auditable.
"""
import sys, cv2, hashlib
from PIL import Image
from pycocotools import mask as rle
from pathlib import Path
import joblib, numpy as np,json
base=Path.home()/'kevin/eval_videos'
def read(p):return json.loads(p.read_text())
def data(i):
 c=f'clip{i:02d}'
 src=base/'motion_extraction_20261217/josh_full'/c
 chunks=read(src/'numeric_validation.json')['chunks']
 track=read(base/'demo_interaction_review'/c/'tracking.json')
 cam=read(base/'motion_room_comparison_20261221/josh'/c/'audit.json')['camera']
 pos=np.load(base/'worldr8'/c/'object_world.npz')['position']
 return src,chunks,track,cam,pos
def scene(src,ch):return joblib.load(src/ch['directory']/'scene.pkl')
import xml.etree.ElementTree as ET
def geometry(i):
 rep=read(base/f'worldr8/clip{i:02d}/report.json')
 p=next(Path(f) for f in rep['input_sha256'] if f.endswith('scene.xml'))
 scene=ET.parse(p)
 rec=read(p.parent/'collision_scene_receipt.json')
 return rep,scene,rec
def surfaces(i,rep,s,r):
 tr=read(Path(next(x for x in rep['input_sha256'] if x.endswith('replay_receipt.json'))))['rigid_transform']
 def mesh(name):return np.fromstring(s.find(f'.//mesh[@name="{name}"]').get('vertex'),sep=' ').reshape(-1,3)
 room={x['node']:mesh(x['geom_name'])@np.array(tr['rotation']).T+tr['translation'] for x in r['parametric_room_proxy_coverage'] if x['node'] in ('floor','tabletop','rubber_mat')}
 obj=s.find('.//body[@name="demo_object"]')
 parts=[]
 for g in obj.findall('geom'):
  kind=g.get('type')
  if kind=='mesh':p=mesh(g.get('mesh'))
  else:
   size=np.fromstring(g.get('size'),sep=' ')
   if kind=='box':
    from itertools import product
    p=np.array(list(product([-1,1],repeat=3)))*size
   else:
    a=np.arange(48)*np.pi/24
    p=np.vstack([np.column_stack((size[0]*np.cos(a),size[0]*np.sin(a),np.full(48,sign*size[1]))) for sign in [-1,1]])
  parts.append(p+np.fromstring(g.get('pos','0 0 0'),sep=' '))
 q=np.load(base/f'worldr8/clip{i:02d}/object_world.npz')['quaternion_wxyz']
 assert np.allclose(q,q[0])
 from scipy.spatial.transform import Rotation
 rot=Rotation.from_quat(q[0,[1,2,3,0]]).as_matrix()
 return room,[p@rot.T for p in parts]

cv2.setNumThreads(1)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def decode(m):
    return rle.decode(dict(counts=m['mask']['counts'].encode(),size=m['mask']['size']))

def choose_masks(files,track,bottle):
    """Prefer a single long-lived SAM ID anchored by independent optical flow."""
    options=[]
    for path in files:
        data=read(path)
        assert len(data['frames'])==track['frames']
        grouped={}
        for f,items in enumerate(data['frames']):
            x,y,w,h=track['boxes_xywh'][f]
            for m in items:
                bx,by,bw,bh=rle.toBbox(dict(counts=m['mask']['counts'].encode(),size=m['mask']['size']))
                iw=max(0,min(x+w,bx+bw)-max(x,bx))
                ih=max(0,min(y+h,by+bh)-max(y,by))
                iou=iw*ih/max(1,w*h+bw*bh-iw*ih)
                grouped.setdefault(m['id'],{})[f]=(iou,m)
        for uid,frames in grouped.items():
            score=sum(v[0] for v in frames.values())
            options.append((score,path,uid,frames))
    score,path,uid,frames=max(options,key=lambda x:x[0])
    assert score>track['frames']*.1,(path,score)
    return path,uid,frames

def appearance(rgb,bottle):
    r,g,b=rgb.astype(np.float32).transpose(2,0,1)
    if bottle:
        return (b>r+11)&(b>g+5)&(r<115)
    return (np.maximum(np.maximum(r,g),b)<74)&(abs(r-b)<25)

def associate(src,track,frames,bottle,out):
    rows=[]
    prev=None
    last=-1
    masks=[]
    for f in range(track['frames']):
        img=src/f'rgb/{f:06d}.jpg'
        rgb=cv2.cvtColor(cv2.imread(str(img)),cv2.COLOR_BGR2RGB)
        person=cv2.imread(str(src/f'mask/{f:06d}.png'),0)
        assert person.shape==rgb.shape[:2]==(960,1220)
        row=dict(frame=f,rgb_sha256=digest(img),accepted=False,reason='no_instance')
        rows.append(row)
        mask=np.zeros(person.shape,np.uint8)
        if f in frames:
            iou,m=frames[f]
            mask=decode(m)
            x,y,w,h=cv2.boundingRect(mask)
            sl=np.s_[y:y+h,x:x+w]
            visible=(mask[sl]>0)&(person[sl]==0)
            color=appearance(rgb[sl],bottle)
            fraction=float((visible&color).sum()/max(1,mask.sum()))
            stable=True
            overlap=None
            if prev is not None and f-last<=3:
                overlap=float((prev&mask).sum()/max(1,(prev|mask).sum()))
                stable=overlap>.09 or iou>.44
            reason='accepted'
            if not stable:reason='temporal_jump'
            elif iou<.12 and (overlap is None or overlap<.4):reason='flow_disagrees'
            elif m['score']<.15:reason='weak_sam'
            elif fraction<(.045 if bottle else .10):reason='appearance_or_hand'
            elif not ((13<w<115 and 42<h<225) if bottle else (135<w<460 and 85<h<340)):reason='shape'
            row.update(box=[x,y,x+w,y+h],sam_score=m['score'],flow_iou=iou,appearance=fraction,
                       previous_iou=overlap,reason=reason,accepted=reason=='accepted')
            if row['accepted']:
                prev=mask
                last=f
        # Lossless bit map of each observed outline at native pixel coordinates.
        masks.append(np.packbits(mask,axis=1))
    np.save(out/'masks.npy',np.stack(masks))
    return rows

def observe(index,root):
    clip=f'clip{index:02d}'
    src,chunks,track,cam,pos=data(index)
    out=root/'evidence'/clip
    out.mkdir(parents=True,exist_ok=True)
    bottle=index<=4
    files=sorted((root/'masks').glob(clip+'_*.json'))
    path,uid,frames=choose_masks(files,track,bottle)
    rows=associate(src,track,frames,bottle,out)
    masks=np.load(out/'masks.npy',mmap_mode='r')
    rep,xml,rec=geometry(index)
    room,parts=surfaces(index,rep,xml,rec)
    np.savez(out/'parts.npz',**{str(i):v for i,v in enumerate(parts)})
    C=np.array(cam['position'])
    K=np.array(cam['intrinsics'])
    R=np.array(cam['camera_to_world_rotation'])
    yy,xx=np.indices((400,512))
    u=(xx+.5)*1220/512-.5
    v=(yy+1.5)*960/403-.5
    rays=np.stack([u,v,np.ones_like(u)],axis=-1)@np.linalg.inv(K).T@R.T
    def patch(name,roi):
        x0,y0,x1,y1=np.array(roi)*2.5
        pick=(u>=x0)&(v>=y0)&(u<x1)&(v<y1)
        return pick,(room[name][:,2].max()-C[2])/rays[pick,2]
    anchors=[patch('tabletop',(383,245,467,263) if index<=2 else (384,203,461,219)),patch('floor',(44,338,133,373))]
    points={}
    sources=[*files,src/'numeric_validation.json',base/'demo_interaction_review'/clip/'tracking.json',
             base/'motion_room_comparison_20261221/josh'/clip/'audit.json',base/'worldr8'/clip/'object_world.npz',Path(__file__)]
    for k,ch in enumerate(chunks):
        sources.append(src/ch['directory']/'scene.pkl')
        s=scene(src,ch)
        for j,idx in enumerate(s['img_idx']):
            if k and not j: continue
            f=ch['start']+int(idx)
            row=rows[f]
            assert 'chunk' not in row
            raw=Image.open(src/f'rgb/{f:06d}.jpg').convert('RGB')
            rgb=np.asarray(raw.resize((512,403),Image.Resampling.LANCZOS))[1:401]
            saved=s['rgb_hw3'][j]*255.
            err=float(np.abs(saved-rgb).mean())
            assert err<1.,(clip,f,err)
            z=s['depth_hw'][j]
            conf=s['conf_hw'][j]
            assert z.shape==conf.shape==rgb.shape[:2]
            human=cv2.imread(str(src/f'mask/{f:06d}.png'),0)
            person=cv2.dilate(human,np.ones((5,5),np.uint8))[v.round().astype(int),u.round().astype(int)]>0
            sam=np.unpackbits(masks[f],axis=1)[:,:1220]
            inside=cv2.erode(sam,np.ones((5,5),np.uint8))[v.round().astype(int),u.round().astype(int)]>0
            valid=(conf>.1)&(z>0)&np.isfinite(z)&~person
            ratios=[]
            for region,truth in anchors:
                ok=(valid&~inside)[region]
                ratios.append(float(np.median(truth[ok]/z[region][ok])) if ok.sum()>=30 else None)
            match=inside&valid&appearance(rgb,bottle)
            if not bottle:
                # Favor contrast at lattice struts over uniform areas visible through holes.
                edge=cv2.Canny(rgb,30,85)
                match&=cv2.dilate(edge,np.ones((5,5),np.uint8))>0
            points[str(f)]=np.stack((u[match],v[match],z[match],conf[match]),axis=1).astype('f')
            row.update(chunk=k,depth_frame=j,pixel_mae=err,person_overlap=int((person&inside).sum()),
                       pixel_count=int(match.sum()),anchor_scales=ratios)
    scales=[]
    for k,ch in enumerate(chunks):
        arr=np.array([r['anchor_scales'] for r in rows if r.get('chunk')==k],float)
        st,sf=np.nanmedian(arr,axis=0)
        scale=(st+sf)/2
        safe=bool(np.isfinite(arr).sum(0).min()>=3 and abs(st-sf)<.03*scale)
        scales.append(dict(table=float(st),floor=float(sf),scale=float(scale),valid=safe))
    from collections import Counter
    print(clip,path.name,uid,Counter(r['reason'] for r in rows),scales,flush=True)
    np.savez(out/'pixels.npz',**points)
    doc=dict(clip=clip,camera=cam,frames=rows,scales=scales,instance=uid,source=str(path),
             input_sha256={str(p):digest(p) for p in sources},prior_geometry=rep['input_sha256'],
             surface_z={k:float(g[:,2].max()) for k,g in room.items()},
             method='SAM3 ID selected by total optical track IoU. Frame continuity, color, person exclusion, interior erosion and JOSH RGB verification. Depth in room camera via local metric anchors.',
             point_columns=['source_x_px','source_y_px','JOSH_optical_depth','JOSH_confidence'])
    (out/'observations.json').write_text(json.dumps(doc,indent=1,allow_nan=False))

if __name__=='__main__':
    for i in map(int,sys.argv[2:]):
        observe(i,base/sys.argv[1])
