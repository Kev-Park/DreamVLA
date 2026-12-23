"""Compare old and calibrated translations in depth-tested room views."""
import sys, json, subprocess, hashlib
from pathlib import Path
import cv2, numpy as np, open3d as o3d
from scipy.spatial import ConvexHull
cv2.setNumThreads(1)
base=Path.home()/'kevin/eval_videos'
folder=base/sys.argv[1]
control=sys.argv[2]=='--depth-comparison'
study=base/'object_depth_20261222'
W,H=732,576

def rayscene(v,f):
    scene=o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(np.ascontiguousarray(v,dtype='f'),np.ascontiguousarray(f,dtype='uint32'))
    return scene

def trace(scene,rays):
    hit=scene.cast_rays(o3d.core.Tensor(np.ascontiguousarray(rays,dtype='f')),nthreads=2)
    return hit['t_hit'].numpy(),hit['primitive_normals'].numpy()

def caption(im,text,col):
    im[:32]=[27,23,18]
    cv2.putText(im,text,(12,22),cv2.FONT_HERSHEY_SIMPLEX,.58,col,1,cv2.LINE_AA)
    return im

def render(i):
    clip=f'clip{i:02}'
    images=base/'motion_extraction_20261217/josh_full'/clip/'rgb'
    cache=folder/'cache'/clip
    out=folder/('depth_effect' if control else 'placement')/clip
    out.mkdir(parents=True,exist_ok=False)
    meta=json.loads((cache/'cameras.json').read_text())
    room=np.load(cache/'room_geometry.npz')
    static=rayscene(room['v'],room['f'])
    parts=np.load(study/'evidence'/clip/'parts.npz')
    vs=[];fs=[];nv=0
    for v in parts.values():
        hull=ConvexHull(v)
        fs.append(hull.simplices+nv);vs.append(v);nv+=len(v)
    v=np.vstack(vs)
    lo=v.min(0);hi=v.max(0);mid=(lo+hi)/2
    dynamic=rayscene(v,np.vstack(fs))
    prior=base/('worldr11' if i==5 else 'worldr8')/clip/'object_world.npz'
    if control:prior=folder/'no_object_depth'/clip/'object_world.npz'
    fitted=study/'fit2'/clip/'object_world.npz'
    audit=json.loads((fitted.parent/'association.json').read_text())
    obj=np.load(fitted)
    old=np.load(prior)
    assert np.allclose(obj['quaternion_wxyz'],old['quaternion_wxyz']) and np.allclose(obj['time'],old['time'])
    pos=np.stack((old['position'],obj['position']),axis=1)
    tex=cv2.imread(meta['texture'])
    cameras=[]
    for view in meta['poses']:
        bg=cv2.imread(str(cache/(view['label']+'.png')))
        C=np.array(view['C'])
        R=np.array(view['R'])
        focal=view['focal']
        yy,xx=np.indices((H,W))
        direc=np.stack([(xx+.5-W/2)/focal,(yy+.5-H/2)/focal,np.ones_like(xx)],-1)@R.T
        depth,_=trace(static,np.concatenate((np.broadcast_to(C,direc.shape),direc),axis=2))
        cameras.append((bg,C,R,focal,direc.astype('f'),depth))
    def panel(loc,j):
        bg,C,R,focal,dirs,depth=cameras[j]
        im=bg.copy()
        pc=(v+loc-C)@R
        uv=pc[:,:2]/pc[:,2:]*focal+[W/2,H/2]
        a,b=np.maximum(np.floor(uv.min(0)).astype(int)-3,0)
        c,d=np.minimum(np.ceil(uv.max(0)).astype(int)+3,[W,H])
        if a>=c or b>=d:return im,0
        region=np.s_[b:d,a:c]
        dd=dirs[region]
        rays=np.empty((*dd.shape[:2],6),np.float32)
        rays[:,:,:3]=C-loc;rays[:,:,3:]=dd
        z,norm=trace(dynamic,rays)
        valid=np.isfinite(z)&(z<depth[region]+.0001)
        where=im[region]
        # Grounding cue projected onto the visible receiver, suppressed in midair.
        room_z=depth[region]
        worldz=room_z*dd[:,:,2]+C[2]
        center=loc+mid
        rr=.052 if i<=4 else .18
        dist2=sum((C[k]+room_z*dd[:,:,k]-center[k])**2 for k in (0,1))
        ds=loc[2]+lo[2]-worldz
        ao=.38*np.exp(-dist2/rr**2-np.abs(ds)/.05)*(ds>-.003)
        where[:]=(where*(1-np.nan_to_num(ao)[:,:,None])).astype('uint8')
        pts=C-loc+dd[valid]*z[valid,None]
        n=norm[valid]
        n[np.sum(n*dd[valid],axis=1)>0]*=-1
        if i<=4:
            vx=pts-mid
            angle=(np.arctan2(vx[:,1],vx[:,0])/(2*np.pi)+.4)%1
            row=np.clip((hi[2]-pts[:,2])/(hi[2]-lo[2]),0,.9999)
            color=tex[(row*len(tex)).astype(int),(angle*tex.shape[1]).astype(int)].astype('f')
            color[row<.12]=[88,62,44]
            color[row>.95]=[154,149,143]
            radial=vx.copy();radial[:,2]=0
            radial/=np.maximum(1e-6,np.linalg.norm(radial,axis=1,keepdims=True))
            side=np.abs(n[:,2])<.6
            n[side]=radial[side]
        else:
            color=np.broadcast_to(np.array([46,42,38]),n.shape)
        lighting=.63+.55*np.maximum(0,n@np.array([.25,-.58,.77]))
        where[valid]=np.clip(color*lighting[:,None],0,255).astype('uint8')
        return im,int(valid.sum())
    fn=out/'placement.mp4'
    enc=subprocess.Popen(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','1830x960','-r','30','-i','-','-an','-c:v','libx264','-threads','2','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(fn)],stdin=subprocess.PIPE)
    shown=[];sheets=[]
    try:
        for f,(p0,p1) in enumerate(pos):
            r=audit['frames'][f]
            img=cv2.imread(str(images/f'{f:06d}.jpg'))
            video=caption(cv2.resize(img,(W,H),interpolation=cv2.INTER_AREA),f'Video   /   {clip}    frame {f:03d}    {f/30:.2f} s',(252,252,252))
            panels=[];counts=[]
            for j,label in enumerate(['Source camera','Side camera']):
                for p,title,col in [(p0,'Masks only' if control else 'Earlier',(78,185,255)),(p1,'Masks + depth' if control else 'Calibrated',(201,239,82))]:
                    im,visible=panel(p,j)
                    panels.append(caption(im,title+'   /   '+label,col))
                    counts.append(visible)
            shown.append(counts)
            # The crop follows the observation, independent of the 3D projections.
            box=np.array(r.get('box',r['fitted_bounds']))
            u,w=((box[:2]+box[2:])/2).round().astype(int)
            u=np.clip(u,244,976);w=np.clip(w,192,768)
            crop=cv2.resize(img[w-192:w+192,u-244:u+244],(W,H))
            caption(crop,'Video detail   /   '+r['position_source']+'   /   '+str(r['depth_inliers'])+' JOSH pixels',(240,235,220))
            crop[-57:]=[27,23,18]
            z=(pos[f]+mid-cameras[0][1])@cameras[0][2][:,2]
            cv2.putText(crop,f'Optical depth   {z[0]:.3f} m  to  {z[1]:.3f} m      shift {(z[1]-z[0])*100:+.1f} cm',(12,H-34),0,.59,(240,240,240),1,cv2.LINE_AA)
            cv2.putText(crop,'Fixed rotation   /   Object only   /   Side views are predictions',(12,H-10),0,.54,(195,202,203),1,cv2.LINE_AA)
            frame=np.vstack([np.hstack([video,*panels[:2]]),np.hstack([crop,*panels[2:]])])
            frame=cv2.resize(frame,(1830,960),interpolation=cv2.INTER_AREA)
            enc.stdin.write(frame.tobytes())
            if f in [0,len(pos)//2,len(pos)-1]:sheets.append(frame)
            if f%60==0:print('VIEW',clip,f,counts,flush=True)
    finally:
        enc.stdin.close()
        assert enc.wait()==0
    cv2.imwrite(str(out/'placement.jpg'),np.vstack(sheets))
    files=[prior,fitted,cache/'cameras.json',cache/'room_geometry.npz',study/'evidence'/clip/'parts.npz',Path(__file__)]
    data=dict(meta=meta,frames=len(shown),visible_pixels=shown,sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        optical_depth_m=((pos+mid-cameras[0][1])@cameras[0][2][:,2]).tolist(),accepted=False,
        scope='Tracked collision solids shaded with inferred materials and contact darkening in textured room. Source and predicted side camera. No hand, robot or static object duplicate. Distance uses bounding volume center.')
    (out/'placement.json').write_text(json.dumps(data))
    print('PLACEMENT_COMPLETE',clip,np.min(shown,axis=0),flush=True)

for i in map(int,sys.argv[3:] if control else sys.argv[2:]):render(i)
