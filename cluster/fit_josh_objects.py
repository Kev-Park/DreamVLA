"""Calibrate object translation against SAM3 video masks and JOSH optical depth.

This module leaves orientation and G1 kinematics unchanged. All lengths are in
the registered parametric room. No attachment to a hand is assumed.
"""
from pathlib import Path
import hashlib,json,subprocess
import numpy as np
import cv2
from scipy.sparse import diags,kron,eye,block_diag
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def calibrate(clip,parent,dest,observations,*,depth_control=False):
    src=observations/clip
    raw=json.loads((src/'observations.json').read_text())
    frames=raw['frames']
    n=len(frames)
    bottle=int(clip[-2:])<=4
    masks=np.load(src/'masks.npy',mmap_mode='r')
    points=dict(np.load(src/'pixels.npz'))
    parts=list(dict(np.load(src/'parts.npz')).values())
    vertices=np.vstack(parts)
    origin=(vertices.max(0)+vertices.min(0))/2
    vertices=vertices[ConvexHull(vertices).vertices]-origin
    previous=np.load(parent/'object_world.npz')
    original=previous['position']+origin
    assert len(original)==n and np.allclose(previous['quaternion_wxyz'],previous['quaternion_wxyz'][0])
    rotation=Rotation.from_quat(previous['quaternion_wxyz'][0,[1,2,3,0]]).as_matrix()
    local=vertices@rotation
    extent=(local.max(0)-local.min(0))/2
    center=(local.max(0)+local.min(0))/2
    cam=raw['camera']
    K=np.array(cam['intrinsics'])
    C=np.array(cam['position'])
    R=np.array(cam['camera_to_world_rotation'])
    fx=K[0,0]
    def project(x):
        p=(x-C)@R
        return p[...,:2]*fx/p[...,2:]+K[:2,2]
    def bounds(x):
        uv=project(x[:,None]+vertices)
        return np.c_[uv.min(1),uv.max(1)]
    def center_size(b):
        return np.c_[.5*(b[:,2:]+b[:,:2]),b[:,2:]-b[:,:2]]
    old_box=bounds(original)
    observed=np.array([r.get('box',[0]*4) for r in frames],float)
    features=center_size(observed)
    ok=np.array([r['accepted'] for r in frames])
    size=np.median(features[:15,2:][ok[:15]],axis=0)
    # Partial silhouettes can consist solely of the cap or bottom. Do not fit
    # their centers as though they described an entire object.
    full=ok & (features[:,2:]>=size*[.63,.73]).all(1) & (features[:,2:]<=size*[1.55,1.42]).all(1)
    assert full[:15].sum()>=7 and full.sum()>.4*n
    anchor=np.median(features[:12,:2],0)
    motion=np.linalg.norm(features[:,:2]-anchor,axis=1)
    onset=next((f for f in range(n-4) if np.all((motion[f:f+5]>10)&full[f:f+5])),None)
    assert onset is not None
    rest=np.arange(n)<max(1,onset-4)
    if not bottle:
        tail=np.median(features[-12:,:2],0)
        near=(np.linalg.norm(features[:,:2]-tail,axis=1)<10)&full
        for f in range(n-1,onset,-1):
            if not near[f]:break
            rest[f]=True
    support=np.full(n,raw['surface_z']['tabletop'] if int(clip[-2:])<3 else raw['surface_z']['rubber_mat'] if bottle else 0.)
    if not bottle:support[onset:]=raw['surface_z']['tabletop']
    support+=.0003-vertices[:,2].min()
    # Sparse second differences in meters. Use small velocities on visually
    # stationary spans. Do not impose a grasp phase or optimize against the G1.
    D=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n))
    E=diags([-1.,1.],[0,1],shape=(n-1,n))
    weight=np.where(rest[:-1]&rest[1:],.00065,.035)
    reg=kron((D.T@D)/.0017**2+E.T@diags(1/weight**2)@E,eye(3),format='csr')
    rays={}
    status=['no_depth_frame']*n
    for r in frames:
        f=r['frame']
        if 'chunk' not in r:continue
        scl=raw['scales'][r['chunk']]
        samples=points[str(f)]
        if not r['accepted']:status[f]='unverified_mask'
        elif not scl['valid']:status[f]='scale_disagreement'
        elif len(samples)<10:status[f]='sparse_pixels'
        elif any(abs(v/scl['scale']-1)>.065 for v in r['anchor_scales'] if v is not None):status[f]='scale_drift'
        else:
            uv=samples[:,:2]
            directions=np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K).T@R.T
            rays[f]=(directions@rotation,samples[:,2]*scl['scale'])
            status[f]='pending'
    def measure(x):
        # Ray intersections with cylinder side or crate outer walls. Ignore cap
        # and open top, plus points near tangency or off the projected surface.
        values=np.zeros(n)
        used={}
        for f,(dirs,z) in rays.items():
            o=(C-x[f])@rotation-center
            if bottle:
                a=(dirs[:,:2]**2).sum(1)
                b=dirs[:,:2]@o[:2]
                disc=b*b-a*(o[:2]@o[:2]-min(extent[:2])**2)
                t=(-b-np.sqrt(np.maximum(0,disc)))/np.maximum(a,1e-8)
                valid=(disc>0)&(abs(o[2]+t*dirs[:,2])<.91*extent[2])
            else:
                with np.errstate(divide='ignore'):
                    lo=(-extent-o)/dirs
                    hi=(extent-o)/dirs
                enter=np.minimum(lo,hi)
                t=enter.max(1)
                valid=(t<np.maximum(lo,hi).min(1))&(enter.argmax(1)!=2)
            e=z-t
            gate=.26 if bottle else .31
            good=valid&(abs(e)<gate)
            status[f]='off_surface'
            if good.sum()<8:continue
            median=np.median(e[good])
            band=.038 if bottle else .055
            ids=np.where(good&(abs(e-median)<band))[0]
            status[f]='inconsistent_depth'
            if len(ids)<8 or len(ids)<valid.sum()*(.5 if bottle else .32):continue
            peak=np.ptp(points[str(f)][ids,:2],axis=0)
            if max(peak)<(8 if bottle else 25):continue
            values[f]=np.median(e[ids])
            used[f]=ids
            status[f]='depth'
        return values,used

    # First estimate image-only pose and check correspondences against its
    # predicted visible surface. Recompute depth inliers during refinement.
    x=original.copy()
    for iteration in range(18):
        b=center_size(bounds(x))
        residual=features-b
        jac=np.stack([(center_size(bounds(x+axis*.0001))-b)/.0001 for axis in np.eye(3)],axis=2)
        sigma=np.array([3.6,4.0,10.,18.]) if bottle else np.array([6.,7.,28.,32.])
        wi=full[:,None]/sigma**2
        if iteration>=4:wi=wi/np.maximum(1.,abs(residual)/sigma/3)
        H=np.einsum('nki,nk,nkj->nij',jac,wi,jac)
        rhs=np.einsum('nki,nk->ni',jac,wi*residual)
        H+=np.eye(3)/.24**2
        rhs+=(original-x)/.24**2
        H[:,2,2]+=rest/.00025**2
        rhs[:,2]+=rest*(support-x[:,2])/.00025**2
        if iteration>=5:
            delta,inliers=measure(x)
            if iteration==5:visual=x.copy()
            for f in (() if depth_control else inliers):
                w=1/(.029 if bottle else .052)**2
                w*=min(1.,.09/(abs(delta[f])+1e-8))
                H[f]+=w*np.outer(R[:,2],R[:,2])
                rhs[f]+=w*delta[f]*R[:,2]
        shift=spsolve(block_diag(list(H),format='csr')+reg,rhs.ravel()-reg@x.ravel()).reshape(n,3)
        x+=np.clip(shift,-.065,.065)
    assert np.isfinite(x).all()
    return x-origin,dict(src=src,raw=raw,parent=parent,frames=frames,original=original,origin=origin,full=full,
        ok=ok,old_box=old_box,observed=observed,rest=rest,onset=onset,parts=parts,masks=masks,points=points,
        project=project,bounds=bounds,measure=measure,status=status,visual=visual,unconstrained=x.copy(),
        inputs=[src/name for name in ['observations.json','parts.npz','pixels.npz','masks.npy']]+[Path(__file__),parent/'refined.npz',parent/'object_world.npz'])

def diagnostics(clip,dest,body,ctx):
    raw=ctx['raw']
    frames=ctx['frames']
    n=len(frames)
    root=ctx['src'].parents[2]/'motion_extraction_20261217'/'josh_full'/clip/'rgb'
    x=body+ctx['origin']
    predicted=ctx['bounds'](x)
    residual,used=ctx['measure'](x)
    labels=ctx['status']
    observed=ctx['observed']
    full=ctx['full']
    summary={}
    for name,b in [('prior',ctx['old_box']),('candidate',predicted)]:
        ce=np.linalg.norm((b[:,:2]+b[:,2:]-observed[:,:2]-observed[:,2:])/2,axis=1)
        scores=ce[full]
        summary[name]=dict(median_center_px=float(np.median(scores)),p95_center_px=float(np.percentile(scores,95)),
                           max_center_px=float(scores.max()),worst_frame=int(np.argmax(ce*full)),
                           first_center_px=float(ce[0]),last_center_px=float(ce[-1]))
        for r,val in zip(frames,ce):
            r[name+'_center_error_px']=float(val) if full[r['frame']] else None
    all_points=[]
    fps=30
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-f','rawvideo','-pixel_format','bgr24','-video_size','1080x600',
        '-framerate',str(fps),'-i','-','-threads','1','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(dest/'association.mp4')],stdin=subprocess.PIPE)
    colors=[(0,132,255),(255,215,5)]
    images=[]
    def compare(mask,model):
        overlap=np.count_nonzero(mask & model)/max(1,np.count_nonzero(mask | model))
        limits=[]
        for im in (mask,model):
            limits.append(cv2.morphologyEx(im,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8)))
        dist=[cv2.distanceTransform(1-limits[j],cv2.DIST_L2,3)[limits[1-j]>0] for j in range(2)]
        return overlap,float(np.mean(np.concatenate(dist)))
    try:
        for f,r in enumerate(frames):
            framepath=root/f'{f:06d}.jpg'
            assert sha(framepath)==r['rgb_sha256']
            img=cv2.imread(str(framepath))
            mask=np.unpackbits(ctx['masks'][f],axis=1)[:,:1220].copy()
            r.update(full_outline=bool(full[f]),depth_status=labels[f],depth_inliers=0,
                prior_bounds=ctx['old_box'][f].tolist(),fitted_bounds=predicted[f].tolist(),
                depth_residual_m=None,position_source='mask' if full[f] else 'inferred')
            ids=used.get(f)
            if ids is not None:
                r.update(depth_inliers=len(ids),depth_residual_m=float(residual[f]),
                         position_source='mask+depth' if full[f] else 'partial+depth')
                pix=ctx['points'][str(f)][ids]
                # Include all accepted coordinates with metric room-camera depth.
                scale=raw['scales'][r['chunk']]['scale']
                calibrated=pix[:,2]*scale
                K=np.array(raw['camera']['intrinsics'])
                ray=np.c_[pix[:,:2],np.ones(len(pix))]@np.linalg.inv(K).T
                xyz=ray*calibrated[:,None]@np.array(raw['camera']['camera_to_world_rotation']).T+raw['camera']['position']
                all_points.append(np.c_[np.full(len(ids),f),pix,calibrated,xyz].astype('f'))
            contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
            cv2.drawContours(img,contours,-1,(102,241,126) if r['accepted'] else (45,40,220),2)
            for j,(stage,location) in enumerate([('prior',ctx['original'][f]),('candidate',x[f])]):
                outline=np.zeros(mask.shape,np.uint8)
                for part in ctx['parts']:
                    poly=cv2.convexHull(np.rint(ctx['project'](part+location-ctx['origin'])).astype('int32'))
                    cv2.fillConvexPoly(outline,poly,1)
                cv2.drawContours(img,cv2.findContours(outline,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,colors[j],2)
                if full[f]:
                    # Evaluate both stages on the same ROI, without clipping to the mask.
                    box=np.r_[np.minimum(observed[f,:2],ctx['old_box'][f,:2] if stage=='prior' else predicted[f,:2]),
                              np.maximum(observed[f,2:],ctx['old_box'][f,2:] if stage=='prior' else predicted[f,2:])]
                    a,b,c,d=np.rint(box+[-6,-6,6,6]).astype(int)
                    sl=np.s_[max(0,b):min(960,d),max(0,a):min(1220,c)]
                    r[stage+'_iou'],r[stage+'_boundary_px']=compare(mask[sl],outline[sl])
            if ids is not None:
                for u,v in pix[:,:2].round().astype(int):
                    cv2.circle(img,(u,v),1,(240,51,255),-1)
            u,v=np.clip(((predicted[f,:2]+predicted[f,2:])/2).astype(int),[225,225],[995,735])
            canvas=np.zeros((600,1080,3),np.uint8)
            canvas[:480,:610]=cv2.resize(img,(610,480),interpolation=cv2.INTER_AREA)
            canvas[15:465,620:1070]=img[v-225:v+225,u-225:u+225]
            for text,pt,color in [
                (f'{clip}    frame {f:03}   {f/30:.2f} s    {r["position_source"]}    {labels[f]}    pixels {r["depth_inliers"]}',(14,512),(245,245,245)),
                ('SAM 3 outline',(14,549),(102,241,126)),('Earlier projection',(235,549),colors[0]),
                ('Fitted projection',(500,549),colors[1]),('JOSH inliers',(820,549),(240,51,255)),
                ('Red = rejected instance. Orientation fixed. No motion acceptance implied.',(14,582),(189,189,189))]:
                cv2.putText(canvas,text,pt,cv2.FONT_HERSHEY_SIMPLEX,.63,color,1,cv2.LINE_AA)
            proc.stdin.write(canvas.tobytes())
            if f in (0,n//2,n-1):images.append(canvas.copy())
    finally:
        proc.stdin.close()
        assert proc.wait()==0
    cv2.imwrite(str(dest/'association.jpg'),np.vstack(images))
    points=np.concatenate(all_points) if all_points else np.empty((0,9),np.float32)
    np.save(dest/'depth_inliers.npy',points)
    for stage,poses in [('prior',ctx['original']),('candidate',x)]:
        summary[stage].update(median_iou=float(np.median([r[stage+'_iou'] for r in frames if r['full_outline']])),
                median_boundary_px=float(np.median([r[stage+'_boundary_px'] for r in frames if r['full_outline']])),
                peak_step_m=float(np.linalg.norm(np.diff(poses,axis=0),axis=1).max()),
                peak_accel_m_s2=float(np.linalg.norm(np.diff(poses,n=2,axis=0),axis=1).max()*900))
    from collections import Counter
    summary.update(accepted_instances=int(ctx['ok'].sum()),full_outline_frames=int(full.sum()),frames=n,
                   depth_support=len(used),keyframes=len(ctx['points']),onset=ctx['onset'],
                   depth_after_onset=sum(int(f>=ctx['onset']) for f in used),
                   supported_pixels=len(points),max_image_mae=max(r.get('pixel_mae',0.) for r in frames),
                   depth_checks=dict(Counter(labels)),source_counts=dict(Counter(r['position_source'] for r in frames)),
                   max_pose_change_m=float(np.linalg.norm(x-ctx['original'],axis=1).max()),
                   median_depth_influence_m=float(np.median(np.linalg.norm(ctx['unconstrained']-ctx['visual'],axis=1))),
                   input_hashes={str(path):sha(path) for path in ctx['inputs']},
                   point_columns=['frame','u','v','raw_Z','confidence','calibrated_Z','world_x','world_y','world_z'],
                   scope='Fixed geometry, orientation and robot. Center errors on complete SAM bounds, not independent labels. Mask IoU includes occlusion. Depth support is a final geometric recheck. Missing/partial frames use temporal and geometric constraints. No new physical validation.')
    raw['summary']=summary
    (dest/'association.json').write_text(json.dumps(raw,indent=1,allow_nan=False))
    print('ASSOCIATED',clip,summary['source_counts'],summary['prior']['median_center_px'],summary['candidate']['median_center_px'],flush=True)
