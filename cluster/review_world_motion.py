"""Compare frozen JOSH/Pi3X -> Holosoma, floor placement and Kimodo in the registered room."""
import hashlib, json, sys, subprocess
from pathlib import Path
import cv2
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as Rot
from scipy.ndimage import gaussian_filter1d

base = Path.home()/'kevin/eval_videos'
cv2.setNumThreads(1)

def compose(q, R, t):
    out=q.copy()
    out[:,:3]=q[:,:3]@R.T+t
    out[:,3:7]=Rot.from_matrix(R@Rot.from_quat(q[:,[4,5,6,3]]).as_matrix()).as_quat()[:,[3,0,1,2]]
    for i in range(1,len(out)):
        if out[i,3:7]@out[i-1,3:7]<0: out[i,3:7]*=-1
    return out

def correct(q, names):
    from kimodo.skeleton import G1Skeleton34
    from kimodo.exports.mujoco import MujocoQposConverter
    from kimodo.postprocess import post_process_motion
    s=G1Skeleton34()
    converter=MujocoQposConverter(s)
    idx=list(range(7))+[6+names.index(n.replace('_skel','_joint')) for n in converter._mujoco_joint_including_root_list[1:]]
    assert len(set(idx))==36
    x=q[:,idx].astype('float32')
    motion=converter.qpos_to_motion_dict(x,30.)
    back=converter.dict_to_qpos(motion).reshape(x.shape)
    back[np.sum(back[:,3:7]*x[:,3:7],axis=1)<0,3:7]*=-1
    error=float(abs(back-x).max())
    assert np.allclose(back[:,:7],x[:,:7],atol=1e-5) and error<.02,error
    y=post_process_motion(motion['local_rot_mats'][None],motion['root_positions'][None],
                          motion['foot_contacts'][None].float(),s)
    result=q.copy()
    result[:,idx]=converter.dict_to_qpos(y).reshape(x.shape)
    result[:,idx[7:]]-=back[:,7:]-x[:,7:]
    return compose(result,np.eye(3),np.zeros(3)),error

def run(clip,dest,inputs=None):
    if inputs is None:
        source=base/('demo_reconstruction_v12_'+('clip03_registered_collision_exact' if clip=='clip03' else 'registered_collision_remaining')+'_20261215')/clip
        raw=base/'motion_extraction_20261217/holosoma_josh/review'/clip/'dreamcontrol_motion.npz'
        audit=base/'motion_room_comparison_20261221/josh'/clip/'audit.json'
        video=base.parent/'incoming/demo_vid'/f'{clip}.mov'
    else:
        source,raw,audit,video=(inputs[k] for k in ('scene','holosoma','registration','video'))
    registration=json.loads(audit.read_text())
    receipt=source/'collision_scene_receipt.json'
    info=json.loads(receipt.read_text())
    replay=inputs['replay'] if inputs else next(Path(k) for k in info['input_sha256'] if 'replay_receipt' in k)
    old=json.loads(replay.read_text())
    def rt(d): return np.array(d['rotation']),np.array(d['translation'])
    R,t=rt(old['rigid_transform'])
    A,b=rt(registration['registration'])
    obj=inputs['object'] if inputs else source/'object_motion.npz'
    data=np.load(obj)
    track=compose(np.c_[data['position'],data['quaternion_wxyz']],R,t)
    g=np.load(raw)
    q=compose(g['qpos'],A,b)
    assert len(q)==len(track) and np.allclose(np.diff(data['time']),1/30,atol=.0001)
    assert np.isfinite(track).all() and np.isclose(g['fps'],30)
    camera=registration['camera']
    prior=old['camera']
    assert np.allclose(camera['intrinsics'],prior['intrinsics'])
    delta=np.asarray(camera['camera_to_world_rotation'])@np.asarray(prior['camera_to_world_rotation']).T
    offset=np.asarray(camera['position'])-delta@prior['position']
    if inputs:
        # Already calibrated in the registered world. Never transform a second time.
        track=np.c_[data['position'],data['quaternion_wxyz']]
    else:
        track=compose(track,delta,offset)
    local=compose(track,R.T,-R.T@t)
    dest.mkdir(parents=True,exist_ok=inputs is not None)
    paths=[obj,raw,audit,receipt,replay,source/'scene.xml',Path(__file__)]
    if inputs:paths.extend([video,inputs['human_view'],inputs['association']])
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if not inputs or inputs['mode']=='refine':
        np.savez(dest/'object_world.npz',position=track[:,:3],quaternion_wxyz=track[:,3:],time=data['time'])
    meta=dict(clip=clip,input_sha256=hashes,object_transform=dict(rotation=(delta@R).tolist(),translation=(delta@t+offset).tolist()),robot_transform=registration['registration'],
              frame='Detailed room world, Z-up meters, per clip. Object body origin. Active wxyz rotation.',
              source='Legacy video-guided object trajectory including inferred poses, independent of robot. No new pose estimator.',
              pipeline='JOSH with Pi3X initialization -> Holosoma -> DreamControl G1',
              stages={},accepted=False)
    if inputs:
        meta.update(source="Fixed calibrated world track",object_transform=dict(rotation=np.eye(3).tolist(),translation=[0.,0.,0.]))
    def save(): (dest/'report.json').write_text(json.dumps(meta,indent=2))
    save()
    m=mj.MjModel.from_xml_path(str(source/'scene.xml'))
    m.opt.disableflags=0
    d=mj.MjData(m)
    names=[m.joint(i).name for i in range(m.njnt)]
    assert m.jnt_type[0]==mj.mjtJoint.mjJNT_FREE and m.jnt_bodyid[0]==m.body('pelvis').id
    assert names[1:]==list(g['joint_names'][1:])
    names[0]=str(g['joint_names'][0])
    room={m.geom(r['geom_name']).id:r['node'] for r in info['parametric_room_proxy_coverage'] if r.get('geom_name')}
    feet=[m.geom(side+'_ankle_roll_link').id for side in ('left','right')]
    def verts(j):
        mesh=m.geom_dataid[j]
        start=m.mesh_vertadr[mesh]
        return m.mesh_vert[start:start+m.mesh_vertnum[mesh]].astype(float)
    foot_pts=[verts(j) for j in feet]
    def set_pose(row,i):
        d.qpos[:]=row
        d.qpos[:3]=R.T@(row[:3]-t)
        d.qpos[3:7]=Rot.from_matrix(R.T@Rot.from_quat(row[[4,5,6,3]]).as_matrix()).as_quat()[[3,0,1,2]]
        d.mocap_pos[0]=local[i,:3]
        d.mocap_quat[0]=local[i,3:7]
        mj.mj_kinematics(m,d)
    def soles():
        return np.array([(v@(R[2]@d.geom_xmat[j].reshape(3,3))+R[2]@d.geom_xpos[j]+t[2]).min() for j,v in zip(feet,foot_pts)])
    def heights(x):
        h=[]
        for i,row in enumerate(x):
            set_pose(row,i)
            h.append(soles())
        return np.array(h)
    print('START',clip,len(q),flush=True)
    objid=m.body('demo_object').id
    def kind(j):
        if j in room:return 'floor' if room[j]=='floor' else 'room'
        body=m.geom_bodyid[j]
        while body>0:
            if body==objid:return 'object'
            body=m.body_parentid[body]
        return 'robot'
    kinds=[kind(j) for j in range(m.ngeom)]
    # Draw convex silhouettes of the measured collision geometry in both views.
    draw={}
    for j in range(m.ngeom):
        if not (m.geom_contype[j] or m.geom_conaffinity[j]):continue
        if j in room and not any(k in room[j].lower() for k in ('table','apron','leg','net')):continue
        if m.geom_type[j]==7:
            from scipy.spatial import ConvexHull
            v=verts(j)
            draw[j]=v[ConvexHull(v).vertices]
        else:
            from itertools import product
            draw[j]=np.array(list(product([-1,1],repeat=3)))*m.geom_aabb[j,3:]+m.geom_aabb[j,:3]
    C=np.array(camera['position'])
    V=np.array(camera['camera_to_world_rotation'])
    K=np.array(camera['intrinsics'],float)
    K[:2]*=np.array([305/K[0,2],240/K[1,2]])[:,None]
    alt=C+.85*V[:,0]+[0,0,.3]
    z=q[:,:3].mean(0)-alt
    z/=np.linalg.norm(z)
    right=np.cross(z,[0,0,1])
    right/=np.linalg.norm(right)
    cameras=[(C,V),(alt,np.column_stack([right,np.cross(z,right),z]))]
    support=[j for j,n in room.items() if n in ('floor','rubber_mat')]
    pads=[j for j in range(m.ngeom) if m.geom_bodyid[j] in m.geom_bodyid[feet] and m.geom_contype[j]]
    def gap():
        return min(mj.mj_geomDistance(m,d,j,k,1.,None) for j in pads for k in support)
    def place(x):
        y=x.copy()
        for i,row in enumerate(y):
            for _ in range(3):
                set_pose(row,i)
                dz=.00005-gap()
                if abs(dz)<1e-6:break
                row[2]+=dz
        return y

    def fit_track():
        from scipy.sparse import diags,eye,kron,block_diag
        from scipy.sparse.linalg import spsolve
        n=len(track)
        D=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n))
        reg=kron(eye(n)*.001+.4*(D.T@D),eye(3),format='csr')
        objs=np.array([j for j in range(m.ngeom) if kinds[j]=='object' and m.geom_contype[j]])
        static=np.array(list(room))
        start=track[:,:3].copy()
        # Object pose is independent of the replayed robot. Use explicit signed
        # distances because native filtering skips mocap vs. static collisions.
        set_pose(q[0],0)
        mj.mj_fwdPosition(m,d)
        cache={}
        for k in static:
            axes=d.geom_xmat[k].reshape(3,3)
            p=d.geom_xpos[k]+axes@m.geom_aabb[k,:3]
            radius=abs(axes)@m.geom_aabb[k,3:]
            cache[k]=(p-radius,p+radius)
        low,high=np.asarray(list(cache.values())).transpose(1,0,2)
        for iteration in range(18):
            blocks=[];rhs=[];worst=0.
            for i,row in enumerate(q):
                set_pose(row,i)
                mj.mj_kinematics(m,d)
                H=np.zeros((3,3));v=np.zeros(3)
                p=d.geom_xpos[objs]
                radius=m.geom_rbound[objs,None]+.001
                test=((p[:,None,:]+radius[:,None,:]>=low)&(p[:,None,:]-radius[:,None,:]<=high)).all(2)
                for k in np.flatnonzero(test.any(0)):
                    best=.00015;normal=None
                    for j in objs[test[:,k]]:
                        endpoints=np.zeros(6)
                        dist=mj.mj_geomDistance(m,d,int(j),int(static[k]),.005,endpoints)
                        if dist<best and abs(dist)>1e-10:
                            best=dist
                            normal=R@(endpoints[:3]-endpoints[3:])/dist
                    if normal is not None:
                        worst=max(worst,-best)
                        H+=np.outer(normal,normal)
                        v+=normal*(.00025-best)
                blocks.append(H);rhs.append(v)
            print('OBJECT',iteration,worst,flush=True)
            if worst<1e-6:break
            du=spsolve(block_diag(blocks,format='csr')+reg,np.ravel(rhs)).reshape(n,3)
            track[:,:3]+=np.clip(du,-.02,.02)
            local[:]=compose(track,R.T,-R.T@t)
        meta['object_max_translation_change_m']=float(np.linalg.norm(track[:,:3]-start,axis=1).max())
        meta['object_orientation_modified']=False
        np.savez(dest/'object_world.npz',position=track[:,:3],quaternion_wxyz=track[:,3:],time=data['time'])
    def avoid(x, refine=False, lower=False):
        # Sequentially linearize native contact distances across the full clip.
        # Coupled second differences penalize abrupt changes in the correction.
        from scipy.sparse import diags,kron,eye,block_diag
        from scipy.sparse.linalg import spsolve
        joints=[i for i,name in enumerate(names) if any(w in name for w in ('shoulder','elbow','wrist','waist'))]
        if lower:
            joints.extend(i for i,name in enumerate(names) if 'hip_' in name or 'ankle_' in name)
        cols=m.jnt_qposadr[joints]
        dof=m.jnt_dofadr[joints]
        low,high=m.jnt_range[joints].T
        n,k=len(x),len(cols)
        D=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n))
        reg=kron(eye(n)*.00001+.003*(D.T@D),eye(k),format='csr')
        y=x.copy()
        jac=np.zeros((3,m.nv))
        best=None
        for step in range(60 if refine else 32):
            blocks=[];rhs=[];worst=0.;count=0
            for i,row in enumerate(y):
                set_pose(row,i)
                mj.mj_fwdPosition(m,d)
                H=np.zeros((k,k));v=np.zeros(k)
                seen=set()
                for ct in sorted(d.contact,key=lambda c:c.dist):
                    if ct.dist>=0:continue
                    a,b=map(int,ct.geom)
                    if lower and any(room.get(j) in ('floor','rubber_mat') for j in (a,b)):continue
                    if 'robot' not in (kinds[a],kinds[b]):continue
                    u,w=int(m.geom_bodyid[a]),int(m.geom_bodyid[b])
                    pair=tuple(sorted((a,b) if refine else (u,w)))
                    if pair in seen:continue
                    J=np.zeros(k)
                    for body,sign in [(u,-1),(w,1)]:
                        if body:
                            mj.mj_jac(m,d,jac,None,ct.pos,body)
                            J+=sign*(ct.frame[:3]@jac[:,dof])
                    if np.linalg.norm(J)<1e-6:continue
                    seen.add(pair)
                    worst=max(worst,-ct.dist)
                    count+=1
                    H+=np.outer(J,J)
                    v+=J*((.0003 if refine else .002)-ct.dist)
                blocks.append(H);rhs.append(v)
            print('CONTACT',step,count,round(worst,5),flush=True)
            score=(worst>.001,count,worst)
            if best is None or score<best[0]:best=(score,y.copy())
            if not count:break
            shift=y[:,cols]-x[:,cols]
            update=spsolve(block_diag(blocks,format='csr')+reg+eye(n*k)*.0005,
                           np.ravel(rhs)-(0 if refine else reg@shift.ravel())).reshape(n,k)
            y[:,cols]=np.clip(y[:,cols]+np.clip(update,-.07,.07),low,high)
        return best[1]
    def review(stage,x):
        import contact_depth_view as depth
        module=Path(depth.__file__)
        hashes[str(module)]=hashlib.sha256(module.read_bytes()).hexdigest()
        assert np.isfinite(x).all()
        h=heights(x)
        frames={};pairs={};sheets=[];gaps=[]
        renderer=depth.ContactView(draw,kinds,room,m,d,R,t,K)
        cap=cv2.VideoCapture(str(video))
        proc=subprocess.Popen(['ffmpeg','-loglevel','error','-f','rawvideo','-pixel_format','bgr24','-video_size','1830x480','-framerate','30','-i','-','-threads','1','-c:v','libx264','-pix_fmt','yuv420p',str(dest/f'{stage}.mp4')],stdin=subprocess.PIPE)
        try:
            for i,row in enumerate(x):
                set_pose(row,i)
                mj.mj_fwdPosition(m,d)
                gaps.append(gap())
                for contact in d.contact:
                    if contact.dist>=-1e-6:continue
                    a1,a2=map(int,contact.geom)
                    typ='/'.join(sorted([kinds[a1],kinds[a2]]))
                    depths=frames.setdefault(typ,np.zeros(len(x)))
                    depths[i]=max(-contact.dist,depths[i])
                    key=' / '.join(room.get(j,m.geom(j).name) for j in (a1,a2))
                    if -contact.dist>pairs.get(key,[0])[0]:pairs[key]=[float(-contact.dist),i]
                ok,img=cap.read()
                assert ok
                renderer.update()
                panels=[cv2.resize(img,(610,480))]+[renderer.panel(cam) for cam in cameras]
                for img,label in zip(panels,['Video','Collision geometry','Alternate']):
                    cv2.rectangle(img,(0,0),(610,28),(0,0,0),-1)
                    cv2.putText(img,f'{clip} {meta.get("method",stage)} | {i} | {label}',(5,20),0,.5,(255,255,255),1)
                frame=np.hstack(panels)
                proc.stdin.write(frame.tobytes())
                if i in [0,len(x)//2,len(x)-1]:sheets.append(frame)
        finally:
            renderer.close()
            proc.stdin.close()
            cap.release()
            assert proc.wait()==0
        cv2.imwrite(str(dest/f'{stage}.jpg'),np.vstack(sheets))
        np.savez(dest/f'{stage}.npz',qpos=x,time=data['time'],joint_names=names,sole_min_z=h,**frames)
        limited=np.where(m.jnt_limited)[0]
        lo,hi=m.jnt_range[limited].T
        angles=x[:,m.jnt_qposadr[limited]]
        meta['stages'][stage]=dict(support_range_mm=[1000*min(gaps),1000*max(gaps)],max_gap_mm=float(h.min(1).max()*1000),max_sink_mm=float(max(0,-h.min())*1000),
            tabletop=dict(geometry=m.geom(renderer.table).name,top_z_m=float(renderer.top),
                          columns_m=['nearest tabletop distance','bottom height relative to top plane','minimum footprint margin inside edge'],
                          samples=renderer.stats),
            floating_frames_over_1mm=int(sum(h.min(1)>.001)),peak_joint_speed_rad_s=float(abs(np.diff(x[:,7:],axis=0)).max()*30),
            peak_joint_acceleration_rad_s2=float(abs(np.diff(x[:,7:],n=2,axis=0)).max()*900),
            peak_root_step_m=float(np.linalg.norm(np.diff(x[:,:3],axis=0),axis=1).max()),
            limit_violation_rad=float(max(0,(angles-hi).max(),(lo-angles).max())),
            contacts={k:[int(sum(v>.001)),float(v.max()*1000)] for k,v in frames.items()},worst_pairs_m_frame=pairs)
        save()
        print(stage,meta['stages'][stage]['contacts'],flush=True)
    meta['limitations']='Sampled native contacts, registered subset of convex room proxies, no swept or dynamics verification. Depth-tested convex collision hulls and primitive bounds. Contacts report frames over 1 mm and peak mm.'
    if inputs and inputs['mode']=='grasp':
        from cluster.motion_pipeline.grasp import solve
        return solve(inputs,dest,meta,save,review,m,d,set_pose,kinds,R,local,
                     names,gap,support,track,camera)
    if inputs:
        from cluster.motion_pipeline.kinematic import refine
        return refine(inputs,dest,meta,save,review,place(q),m,d,set_pose,kinds,R,local,
                      names,gap,support,track,camera)
    if len(sys.argv)>3 and sys.argv[3]=='depth_replay':
        previous=base/sys.argv[4]/clip
        prior=json.loads((previous/'report.json').read_text())
        assert prior['complete'] and prior['clip']==clip
        for path in (source/'scene.xml',receipt,replay,audit,raw):
            assert prior['input_sha256'][str(path)]==hashes[str(path)]
        for path in (previous/'report.json',previous/'object_world.npz',previous/'refined.npz'):
            hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(previous/'object_world.npz') as obj:
            assert np.array_equal(obj['time'],data['time'])
            track[:]=np.c_[obj['position'],obj['quaternion_wxyz']]
            local[:]=compose(track,R.T,-R.T@t)
            np.savez(dest/'object_world.npz',**dict(obj))
        meta.update(parent=str(previous),method=prior['method'],source='Depth-tested replay of fixed G1 and calibrated object poses.')
        with np.load(previous/'refined.npz') as motion:
            assert np.array_equal(motion['joint_names'],names) and np.array_equal(motion['time'],data['time'])
            review('refined',motion['qpos'])
            with np.load(dest/'refined.npz') as result:
                assert set(result.files)==set(motion.files)
                for key in result.files:
                    assert np.array_equal(result[key],motion[key]),key
        meta['complete']=True
        save()
        return
    if len(sys.argv)>3 and sys.argv[3]=='grounded_parent':
        # Compare to a frozen candidate without changing its actual optimization lineage.
        import window_contact_ik as wi
        import recover_projected_contacts as proj
        original=base/'worldr5'/clip
        candidate=base/sys.argv[4]/clip
        for folder in (original,candidate):
            report=json.loads((folder/'report.json').read_text())
            assert report['complete'] and report['clip']==clip
            for path in (source/'scene.xml',receipt,replay,audit,raw):
                assert report['input_sha256'][str(path)]==hashes[str(path)]
        for path in (original/'support.npz',original/'report.json',candidate/'refined.npz',
                     candidate/'report.json',candidate/'object_world.npz',Path(wi.__file__),Path(proj.__file__)):
            hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        def motion(path):
            with np.load(path) as f:
                assert np.array_equal(f['time'],data['time']) and np.array_equal(f['joint_names'],names)
                return f['qpos']
        x=motion(original/'support.npz')
        y=motion(candidate/'refined.npz')
        # Registration is shared with the original extraction. Only world Z may differ.
        assert np.array_equal(x[:,:2],q[:,:2]) and np.array_equal(x[:,3:],q[:,3:])
        assert np.array_equal(x[:,7:],g['qpos'][:,7:])
        with np.load(candidate/'object_world.npz') as fitted:
            assert np.array_equal(fitted['time'],data['time'])
            track[:]=np.c_[fitted['position'],fitted['quaternion_wxyz']]
            local[:]=compose(track,R.T,-R.T@t)
            np.savez(dest/'object_world.npz',**dict(fitted))
        meta.update(parent=str(original/'support.npz'),method='Grounded parent',
                    source='Registered Holosoma with per-frame root height only. Same calibrated object as the comparison motion.',
                    comparison_motion=str(candidate/'refined.npz'),joint_angles_unchanged=True,
                    root_z_correction_m=(x[:,2]-q[:,2]).tolist())
        review('refined',x)
        solver=proj.ContactRecovery(m,d,set_pose,kinds,R,local,x,names)
        solver.geometry()
        def gaps(z,side):
            result=[]
            for i in range(len(z)):
                solver.pose(z,i,0)
                result.append(float(solver.distance(side)[0]))
            return result
        comparison=dict(candidate_sha256=hashes[str(candidate/'refined.npz')],
                        parent_sha256=hashlib.sha256((dest/'refined.npz').read_bytes()).hexdigest(),
                        comparison=solver.compare(y,camera),initial_translation_m=(y[0,:3]-x[0,:3]).tolist(),
                        original=solver.stats(solver.scan(x,4)),residual=solver.stats(solver.scan(y,4)),
                        final_240hz=solver.stats(solver.scan(y,8)),
                        contact_recovery={s:dict(reference_gap_m=gaps(x,s),candidate_gap_m=gaps(y,s))
                                          for s in ('left','right')})
        (dest/'comparison.json').write_text(json.dumps(comparison,indent=2,allow_nan=False))
        meta['complete']=True
        save()
        return
    if len(sys.argv)>3 and sys.argv[3] in ('contact_ik','placed_ik','polish_ik','recover_ik','locality_ik'):
        import window_contact_ik as wi
        previous=base/('grounded_parent_20261223_v1' if sys.argv[3]=='locality_ik' else 'object_depth_20261222/fit2')/clip
        parent_report=json.loads((previous/'report.json').read_text())
        assert parent_report['complete']
        with np.load(previous/'refined.npz') as frozen:
            assert np.array_equal(frozen['joint_names'],names)
            assert np.array_equal(frozen['time'],data['time'])
            parent=frozen['qpos']
        with np.load(previous/'object_world.npz') as fitted:
            assert np.array_equal(fitted['time'],data['time'])
            track[:]=np.c_[fitted['position'],fitted['quaternion_wxyz']]
            local[:]=compose(track,R.T,-R.T@t)
            np.savez(dest/'object_world.npz',**dict(fitted))
        for p in [previous/'refined.npz',previous/'object_world.npz',previous/'report.json',Path(wi.__file__)]:
            meta['input_sha256'][str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [source/'scene.xml',receipt,replay,audit,raw]:
            assert parent_report['input_sha256'][str(p)]==meta['input_sha256'][str(p)]
        meta.update(parent=str(previous),method='Window IK',source='Calibrated JOSH object track held fixed. Local G1 contact repair.',
                    object_max_translation_change_m=0.,object_orientation_modified=False,
                    root_adaptation='Local translation only for lower-body contacts. The previous arm-only Kimodo tests left hip contacts in clips 3 and 4.',
                    limitations='Robot contacts at 120 Hz on registered collision geometry. Object versus static room at 30 Hz. No continuous or dynamic certificate.')
        if sys.argv[3]=='locality_ik':
            import locality_ik as li
            assert parent_report['joint_angles_unchanged'] and np.array_equal(q[:,3:],parent[:,3:])
            assert np.array_equal(q[:,:2],parent[:,:2])
            evidence=base/'object_depth_20261222/fit2'/clip/'association.json'
            for file in [evidence,Path(li.__file__),Path(__file__).with_name('project_contact_path.py'),
                         Path(__file__).with_name('recover_projected_contacts.py')]:
                hashes[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
            meta.update(method='Locality IK',source='Grounded Holosoma. Fixed SAM3 and JOSH object. No earlier arm corrections.',
                        root_adaptation='Rigid XY only for non-arm obstructions. Reseat feet in Z on measured support.')
            active=['right'] if int(clip[-2:])<=4 else ['left','right']
            solver=li.LocalityIK(m,d,set_pose,kinds,R,local,parent,names)
            onset=json.loads(evidence.read_text())['summary']['onset']
            if len(sys.argv)>4 and sys.argv[4]:
                seed=base/sys.argv[4]/clip
                rep=json.loads((seed/'report.json').read_text())
                assert rep['complete'] and rep['method']=='Locality IK' and rep['parent']==str(previous)
                for file in (seed/'refined.npz',seed/'report.json',seed/'repair.json',seed/'object_world.npz'):
                    hashes[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
                with np.load(seed/'refined.npz') as z,np.load(seed/'object_world.npz') as o:
                    assert np.array_equal(z['joint_names'],names) and np.array_equal(z['time'],data['time'])
                    assert np.array_equal(np.c_[o['position'],o['quaternion_wxyz']],track)
                    y=z['qpos']
                solver.support_geoms=support
                meta['seed']=str(seed)
                log=json.loads((seed/'repair.json').read_text())
                if 'seed' not in rep:
                    y,log=solver.reconcile(y,gap,track[:,:3],active,onset,log)
                x,log=solver.finish(y,gap,track[:,:3],active,onset,log)
            else:
                x,log=solver.run_local(gap,track[:,:3],active,onset)
        elif sys.argv[3] in ('polish_ik','recover_ik'):
            import polish_contact_path as pol
            import project_contact_path as pc
            seed=base/sys.argv[4]/clip
            seed_meta=json.loads((seed/'report.json').read_text())
            assert seed_meta['complete'] and seed_meta['parent']==str(previous)
            for f in [Path(pol.__file__),Path(pc.__file__),seed/'refined.npz',seed/'report.json',seed/'repair.json']:
                meta['input_sha256'][str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
            with np.load(seed/'refined.npz') as z, np.load(seed/'object_world.npz') as o:
                assert np.array_equal(z['joint_names'],names) and np.array_equal(z['time'],data['time'])
                assert np.array_equal(o['position'],track[:,:3]) and np.array_equal(o['quaternion_wxyz'],track[:,3:])
                initial=z['qpos']
            meta.update(root_adaptation=seed_meta['root_adaptation'],seed_path=str(seed),
                        limitations='Native convex robot contacts at 240 Hz. Static object-room distances at 30 Hz. No continuous or dynamic certificate.')
            seed_log=json.loads((seed/'repair.json').read_text())
            if sys.argv[3]=='recover_ik':
                import recover_projected_contacts as proj
                code=Path(proj.__file__)
                meta['input_sha256'][str(code)]=hashlib.sha256(code.read_bytes()).hexdigest()
                solver=proj.ContactRecovery(m,d,set_pose,kinds,R,local,parent,names)
                # The video shows the right hand reaching for the bottle
                # and both hands on the crate. Preserve left-arm clearance
                # without attracting it to a bottle it never picked up.
                active=['right'] if int(clip[-2:])<=4 else ['left','right']
                x,log=solver.recover(initial,seed_log,active)
            else:
                solver=pol.ArmPolish(m,d,set_pose,kinds,R,local,parent,names)
                x,log=solver.polish(initial,seed_log)
        elif sys.argv[3]=='placed_ik':
            import project_contact_path as pc
            code=Path(pc.__file__)
            meta['input_sha256'][str(code)]=hashlib.sha256(code.read_bytes()).hexdigest()
            meta['root_adaptation']='Rigid placement where pelvis contacts remained in window_ik_20261223_v2. Submillimetre support interpolation correction if needed.'
            solver=pc.PlacedRepair(m,d,set_pose,kinds,R,local,parent,names)
            x,log=solver.run_placed(gap,track[:,:3])
        else:
            solver=wi.WindowRepair(m,d,set_pose,kinds,R,local,parent,names)
            x,log=solver.run()
        log['comparison']=solver.compare(x,camera)
        (dest/'repair.json').write_text(json.dumps(log,indent=2,allow_nan=False))
        review('refined',x)
        assert np.array_equal(np.load(dest/'refined.npz')['qpos'],x)
        meta['complete']=True
        save()
        print('CONTACT_IK_COMPLETE',clip,log['residual']['peak_m'],flush=True)
        return
    if len(sys.argv)>3 and sys.argv[3] in ('correction','diffusion'):
        method=sys.argv[3]
        previous=base/'object_depth_20261222/fit2'/clip
        generated=base/sys.argv[4]/clip
        spec=json.loads((generated/'constraints.json').read_text())
        assert spec['complete'] and spec[method]['root_preserved']
        parent=previous/'refined.npz'
        fitted=np.load(previous/'object_world.npz')
        prior_x=np.load(parent)['qpos']
        candidate=generated/(method+'.npz')
        output=np.load(candidate)
        assert np.array_equal(output['joint_names'],names) and np.array_equal(output['time'],data['time'])
        assert np.allclose(fitted['quaternion_wxyz'],track[:,3:]) and np.array_equal(fitted['time'],data['time'])
        for path in [parent,previous/'object_world.npz',candidate,generated/'constraints.json',generated/'anchors.npz']:
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if path.parent==previous:assert digest==spec['input_sha256'][str(path)]
            meta['input_sha256'][str(path)]=digest
        x=output['qpos']
        selected=[6+j for j,nm in enumerate(names) if any(nm.startswith(side+'_'+part)
                  for side in spec['active'] for part in ('shoulder','elbow','wrist'))]
        assert len(selected)==7*len(spec['active'])
        frozen=np.setdiff1d(np.arange(x.shape[1]),selected)
        assert np.array_equal(x[:,frozen],prior_x[:,frozen])
        track[:]=np.c_[fitted['position'],fitted['quaternion_wxyz']]
        local[:]=compose(track,R.T,-R.T@t)
        np.savez(dest/'object_world.npz',**dict(fitted))
        meta.update(parent=str(previous),method=method,source='Frozen calibrated object. Kimodo active arm comparison.',
                    fixed_non_arm_channels=True)
        review('refined',x)
        # Include half-frame queries for the moving object and both trajectories.
        # Midpoints supplement the samples, not a continuous collision certificate.
        def mid(z):
            a=z[:-1];b=z[1:].copy()
            b[np.sum(a[:,3:7]*b[:,3:7],axis=1)<0,3:7]*=-1
            y=(a+b)/2
            y[:,3:7]/=np.linalg.norm(y[:,3:7],axis=1)[:,None]
            return y
        mid_obj=mid(local)
        def extra(y):
            depths=np.zeros(len(y)-1)
            for i,row in enumerate(mid(y)):
                set_pose(row,i)
                d.mocap_pos[0]=mid_obj[i,:3]
                d.mocap_quat[0]=mid_obj[i,3:7]
                mj.mj_fwdPosition(m,d)
                for ct in d.contact:
                    if 'robot' in [kinds[j] for j in ct.geom]:
                        depths[i]=max(depths[i],-ct.dist)
            vel=np.diff(y[:,selected],axis=0)*30
            return dict(midpoint_overlap_gt_1mm=int(sum(depths>.001)),peak_midpoint_mm=float(depths.max()*1000),
                        arm_peak_rad_s=float(abs(vel).max()),arm_peak_rad_s2=float(abs(np.diff(vel,axis=0)).max()*30))
        meta['half_frame_and_arm_checks']={'parent':extra(prior_x),method:extra(x)}
        meta['complete']=True
        save()
        return
    if len(sys.argv)>3 and sys.argv[3] in ('object_depth','object_depth_control'):
        from fit_josh_objects import calibrate, diagnostics
        parent=base/('worldr11' if clip=='clip05' else 'worldr8')/clip
        old_track=np.load(parent/'object_world.npz')
        assert np.allclose(old_track['quaternion_wxyz'],track[:,3:])
        frozen=np.load(parent/'refined.npz')
        assert np.array_equal(frozen['joint_names'],names)
        assert np.allclose(frozen['time'],data['time'])
        x=frozen['qpos']
        control=sys.argv[3]=='object_depth_control'
        track[:,:3],context=calibrate(clip,parent,dest,base/sys.argv[4]/'evidence',depth_control=control)
        local[:]=compose(track,R.T,-R.T@t)
        meta.update(parent=str(parent),source='Tracked SAM3 image masks plus JOSH optical depth in registered room. Translation only. Robot frozen.',
                    parent_motion_sha256=hashlib.sha256((parent/'refined.npz').read_bytes()).hexdigest())
        fit_track()
        if control:
            meta.update(method='No object depth',source='Matched control. No JOSH object depth residual. Same masks, room, support, prior, iterations and contact solver.')
            fit=track[:,:3]+context['origin']
            bounds=context['bounds'](fit)
            delta=bounds-context['observed']
            err=np.linalg.norm((delta[:,:2]+delta[:,2:])/2,axis=1)
            meta['center_px']=[float(e) if f else None for e,f in zip(err,context['full'])]
        else:
            diagnostics(clip,dest,track[:,:3],context)
        review('refined',x)
        assert np.array_equal(np.load(dest/'refined.npz')['qpos'],x)
        meta['complete']=True
        save()
        return
    if len(sys.argv)>3 and sys.argv[3]=='bridge':
        previous=base/'worldr7'/clip
        rep=json.loads((previous/'report.json').read_text())
        meta['parent']=str(previous)
        fitted=np.load(previous/'object_world.npz')
        track[:,:3]=fitted['position']
        local[:]=compose(track,R.T,-R.T@t)
        np.savez(dest/'object_world.npz',**dict(fitted))
        meta['object_max_translation_change_m']=rep['object_max_translation_change_m']
        x=np.load(previous/'refined.npz')['qpos']
        assert clip=='clip05'
        # Bridge the discontinuity in the left arm from its two clean flanks.
        a,b=155,218
        u=np.linspace(0,1,b-a+1)[:,None]
        smooth=u*u*(3-2*u)
        arm=slice(22,29)
        center=(1-smooth)*x[a,arm]+smooth*x[b,arm]
        bump=np.sin(u*np.pi)**2
        best=(1e9,None)
        for roll in [.1,.2,.3,.4,.5,.6,.8,1.]:
            for pitch in [0.,-.2,.2,-.4,.4,-.6,.6]:
                trial=x.copy()
                trial[a:b+1,arm]=center+bump*np.array([pitch,roll,0.,0.,0.,0.,0.])
                bad=0.
                for i in range(a,b+1):
                    set_pose(trial[i],i)
                    mj.mj_fwdPosition(m,d)
                    bad+=sum(ct.dist**2 for ct in d.contact if ct.dist<-.000001 and 'robot' in [kinds[g] for g in ct.geom])
                if bad<best[0]:best=(bad,trial)
                if bad==0:break
            if best[0]==0:break
        trial=best[1]
        if best[0]>0:trial=avoid(trial,True)
        review('refined',trial)
        meta['complete']=True
        save()
        return
    if len(sys.argv)>3 and sys.argv[3] in ('local','window','retry'):
        previous=base/('worldr8' if sys.argv[3]=='window' else 'worldr7')/clip
        rep=json.loads((previous/'report.json').read_text())
        assert rep['complete']
        meta['parent']=str(previous)
        fitted=np.load(previous/'object_world.npz')
        track[:,:3]=fitted['position']
        local[:]=compose(track,R.T,-R.T@t)
        np.savez(dest/'object_world.npz',**dict(fitted))
        meta['object_max_translation_change_m']=rep['object_max_translation_change_m']
        x=np.load(previous/'refined.npz')['qpos']
        # Search smoothly windowed elbow-out seeds on unresolved frames.
        def hits(arr):
            bad=[]
            for i,row in enumerate(arr):
                set_pose(row,i)
                mj.mj_fwdPosition(m,d)
                for ct in d.contact:
                    if ct.dist<-.000001 and 'robot' in [kinds[g] for g in ct.geom]:
                        bad.append((i,float(-ct.dist)))
            return bad
        rng=np.random.default_rng(20261222)
        errors=hits(x)
        if sys.argv[3]=='window' and errors:
            center=max(errors,key=lambda e:e[1])[0]
            ids=np.arange(max(0,center-22),min(len(x),center+23))
            weight=np.cos(np.pi*(ids-center)/46)**2
            order=sorted(ids,key=lambda i:abs(i-center))
            cols=[int(m.joint('left_'+name+'_joint').qposadr[0]) for name in
                  ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow')]
            for scale in [.05,.1,.15,.2,.25,.3,.4]:
                for _ in range(250):
                    trial=x.copy()
                    trial[np.ix_(ids,cols)]+=weight[:,None]*rng.uniform(-scale,scale,4)
                    if np.any(trial[:,cols]<m.jnt_range[np.array(cols)-6,0]) or np.any(trial[:,cols]>m.jnt_range[np.array(cols)-6,1]):continue
                    for i in order:
                        set_pose(trial[i],i)
                        mj.mj_fwdPosition(m,d)
                        if any(ct.dist<-.000001 and 'robot' in [kinds[g] for g in ct.geom] for ct in d.contact):break
                    else:
                        x=trial
                        errors=hits(x)
                        break
                if not errors:break
        for step in range(24 if sys.argv[3]!='window' else 0):
            if not errors:break
            start=max(errors,key=lambda e:e[1])[0]
            window=np.exp(-.5*((np.arange(len(x))-start)/5.)**2)
            seed=x.copy()
            if sys.argv[3]=='retry':
                window=np.exp(-.5*((np.arange(len(x))-start)/11.)**2)
            for side,sign in [('left',1),('right',-1)]:
                for joint in ('shoulder_roll','shoulder_pitch','elbow'):
                    j=m.joint(side+'_'+joint+'_joint')
                    idx=j.qposadr[0]
                    amount=sign*.14 if step==0 and joint=='shoulder_roll' else rng.normal(0,.095)
                    if sys.argv[3]=='retry':
                        amount=0 if side=='right' else rng.uniform(-.32,.32)
                    seed[:,idx]=np.clip(seed[:,idx]+window*amount,*j.range)
            trial=avoid(seed,True)
            new=hits(trial)
            if sum(v*v for i,v in new)<sum(v*v for i,v in errors):
                x,errors=trial,new
        review('refined',x)
        meta['complete']=True
        save()
        return
    if len(sys.argv)>3 and sys.argv[3]=='contact':
        previous=base/'worldr6'/clip
        assert json.loads((previous/'report.json').read_text())['complete']
        meta['parent']=str(previous)
        x=np.load(previous/'refined.npz')['qpos']
        fit_track()
        review('object_fit',x)
        offset=[-.05,-.04] if clip in ('clip05','clip06') else [0.,0.]
        meta['additional_placement_m']=offset
        meta['reason']='Previous arm-only and placement trials left crate/hip and leg contacts.'
        x[:,:2]+=offset
        x[:,7:]=gaussian_filter1d(x[:,7:],1.6,axis=0)
        y=place(avoid(x,True,True))
        review('refined',y)
        meta['complete']=True
        save()
        return
    parent=base/'worldr5'/clip
    if len(sys.argv)>3 and sys.argv[3]=='placement':
        prior=json.loads((parent/'report.json').read_text())
        assert prior['complete'] and all(hashes[k]==v for k,v in prior['input_sha256'].items() if not k.endswith('.py'))
        meta['parent']=str(parent)
        x=np.load(parent/'support.npz')['qpos']
        offset={'clip05':[-.16,-.09],'clip06':[-.16,-.09],'clip02':[-.065,-.045]}.get(clip,[0,0])
        meta['placement_xy_m']=offset
        meta['reason']='Parent waist and arm correction left knee/crate or hand/table overlap. Back away in room XY, preserve object and cameras.'
        x[:,:2]+=offset
        x=place(x)
        review('placed',x)
        # Start with elbows out to escape the hand/hip overlap in the reference.
        for side,sign in [('left',1),('right',-1)]:
            col=int(m.joint(side+'_shoulder_roll_joint').qposadr[0])
            x[:,col]+=sign*.16
        review('refined',avoid(x,True))
        meta['complete']=True
        save()
        return
    review('raw',q)
    grounded=q.copy()
    dz=-np.median(heights(q).min(1))
    grounded[:,2]+=dz
    meta['constant_z_shift_m']=float(dz)
    review('grounded',grounded)
    candidate,meta['conversion_max_error']=correct(grounded,names)
    review('kimodo',candidate)
    meta['correction']='Apply Kimodo angle deltas to cancel converter offset. Separate contact solve from grounded baseline, vertical placement against floor and mat, then coupled arm and waist correction.'
    fitted=place(grounded)
    review('support',fitted)
    review('optimized',avoid(fitted))
    meta['complete']=True
    save()

if __name__=='__main__':
    run(sys.argv[2],base/sys.argv[1]/sys.argv[2])

