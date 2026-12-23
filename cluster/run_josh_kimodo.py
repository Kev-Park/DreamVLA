"""Paired Kimodo hand correction and constrained G1 diffusion on frozen JOSH replays."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
import mujoco as mj
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from kimodo.constraints import (Root2DConstraintSet,FullBodyConstraintSet,
    RightHandConstraintSet,LeftHandConstraintSet,LeftFootConstraintSet,RightFootConstraintSet)
from kimodo.exports.mujoco import MujocoQposConverter
from kimodo.postprocess import post_process_motion
from kimodo.model.loading import instantiate_from_dict
from omegaconf import OmegaConf

root=Path.home()/'kevin'
base=root/'eval_videos'
study=base/'object_depth_20261222'
weights=root/'kimodo_checkpoints/Kimodo-G1-RP-v1'
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

# First/middle/last comparison sheets and hand/object mask timing. Frame numbers
# identify sparse approach and release evidence, never time-dependent rewards.
marks={
1:(60,102,209,209,'Right hand crosses the front of the tabletop bottle. Left hand stays down.'),
2:(68,109,215,215,'Right fingers are on the near side at mid-clip. Wrist stays with the raised bottle.'),
3:(92,148,296,296,'Low right wrist under the apron. Keep the trunk bend and return with the bottle.'),
4:(99,162,323,323,'Right fingers below the table edge. Preserve the forward lean and distinct rise.'),
5:(63,108,232,270,'Both arms straddle the crate under the table. Hands withdraw after placement.'),
6:(48,90,208,248,'Earlier paired lift. Keep the two rim contacts separate, then release.')}
sides=['right','left']

def make_targets(i,q,source,raw,tracker,object_track,assets,report):
    clip=f'clip{i:02}'
    a,touch,last,stop,note=marks[i]
    names=list(source['joint_names'])
    ids={s:np.array([6+names.index(s+'_'+j+'_joint') for j in
             ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')]) for s in sides}
    scene=next(Path(p) for p in report['input_sha256'] if p.endswith('/scene.xml'))
    m=mj.MjModel.from_xml_path(str(scene));d=mj.MjData(m)
    rec=read(scene.parent/'collision_scene_receipt.json')
    original=read(next(Path(p) for p in rec['input_sha256'] if p.endswith('replay_receipt.json')))['rigid_transform']
    A=np.array(original['rotation']);b=np.array(original['translation'])
    room={m.geom(x['geom_name']).id:x['node'] for x in rec['parametric_room_proxy_coverage'] if x.get('geom_name')}
    obj=m.body('demo_object').id
    table=tracker['surface_z']['tabletop']
    # Registered samples of the optimized JOSH surface. Filter blue tabletop
    # returns by chroma and location, never use the moving bottle as an obstacle.
    jpath=base/'josh_native_scene_review_20261221'/clip/'scene_points.npz'
    cloud=np.load(jpath)
    reg=report['robot_transform']
    xyz=cloud['points']@np.asarray(reg['rotation']).T+reg['translation']
    r,g,bl=cloud['colors'].astype(float).T
    keep=(bl>r+30)&(bl>g+8)&(r>85)&(r<200)&(np.abs(xyz[:,2]-table)<.11)&(xyz[:,0]>-1.7)&(xyz[:,0]<1.4)
    surf=xyz[keep]
    assert len(surf)>1000
    tree=cKDTree(surf)
    josh_height=float(np.median(surf[:,2]))
    active=sides[:1] if i<=4 else sides
    xyz_obj=object_track['position']
    Q=Rot.from_quat(object_track['quaternion_wxyz'][:,[1,2,3,0]]).as_matrix()
    V=np.vstack(list(assets.values()))
    center=xyz_obj+(V.max(0)+V.min(0))/2
    table_clear=max(table,josh_height)
    chosen=np.unique(np.r_[np.arange(a+5,stop-3,6),touch,tracker['summary']['onset'],(len(q)//2),last])
    chosen=chosen[(chosen>a+2)&(chosen<=stop)]
    target=q.copy()
    audit=[]
    armcols=np.concatenate([ids[s] for s in active])
    cols=armcols-1
    limits=m.jnt_range[[m.joint(names[j-6]).id for j in armcols]]
    def localquat(z):return Rot.from_matrix(A.T@z).as_quat()[[3,0,1,2]]
    def place(row,f):
        d.qpos[:]=row
        d.qpos[:3]=A.T@(row[:3]-b)
        d.qpos[3:7]=localquat(Rot.from_quat(row[[4,5,6,3]]).as_matrix())
        d.mocap_pos[0]=A.T@(xyz_obj[f]-b);d.mocap_quat[0]=localquat(Q[f])
        mj.mj_fwdPosition(m,d)
    def point(body):
        mat=np.empty((3,m.nv))
        mj.mj_jacBody(m,d,mat,None,body)
        return A@d.xpos[body]+b,A@mat[:,cols]
    def jac(gid,p):
        J=np.zeros((3,m.nv))
        mj.mj_jac(m,d,J,None,p,m.geom_bodyid[gid])
        return J[:,cols]
    def hand(side):
        links=[m.body(side+'_hand_'+suffix+'_link').id for suffix in ('thumb_2','index_1','middle_1')]
        points,mats=zip(*(point(x) for x in links))
        return np.mean(points,0),np.mean(mats,0)
    for f in chosen:
        f=int(f)
        place(q[f],f)
        attach=np.clip(min((f-a)/(touch-a),(stop-f)/(stop-last) if stop>last else 1.),0,1)
        attach=attach*attach*(3-2*attach)
        goals={};ref={}
        for side in active:
            here,_=hand(side)
            if i<=4:
                # Finger centroid just outside the near face, not a welded grasp.
                desired=center[f]+np.array([.002,-.038,.009])
                if i<=2:desired[2]=max(desired[2],table_clear+.064)
            else:
                sign=-1 if side=='right' else 1
                desired=center[f]+Q[f]@np.array([sign*.161,0,.085])
            goals[side]=here+(desired-here)*attach
            ref[side]=here
        x=q[f].copy()
        # The existing JOSH registration and base trajectory stay fixed. Use
        # projected IK only to specify reachable frame targets for Kimodo.
        base_angles=.78*q[f,armcols]+.22*raw[f,armcols]
        best=None;guards=0
        for iteration in range(19):
            place(x,f)
            J=[np.eye(len(cols))*.040];e=[(base_angles-x[armcols])*.040]
            for side in active:
                h,j=hand(side);J.append(j);e.append(goals[side]-h)
                for link,radius in [('elbow_link',.066),('wrist_yaw_link',.051),('hand_middle_1_link',.018)]:
                    at,j=point(m.body(side+'_'+link).id)
                    dist,index=tree.query(at)
                    if dist<radius and dist>1e-6:
                        guards+=1
                        J.append(((at-surf[index])/dist@j)[None,:]*2)
                        e.append(np.array([2*(radius-dist)]))
            for contact in d.contact:
                if contact.dist>=0:continue
                one,two=map(int,contact.geom)
                grad=contact.frame[:3]@(jac(two,contact.pos)-jac(one,contact.pos))
                if np.linalg.norm(grad)<1e-7:continue
                factor=7. if (one in room or two in room) else 4.
                J.append(grad[None,:]*factor);e.append(np.array([(-contact.dist+.001)*factor]))
            J=np.vstack(J);e=np.concatenate(e)
            score=float(e@e)
            if best is None or score<best[0]:best=(score,x.copy())
            step=np.linalg.solve(J.T@J+.003*np.eye(len(cols)),J.T@e)
            x[armcols]=np.clip(x[armcols]+np.clip(step,-.15,.15),*limits.T)
        target[f]=best[1]
        place(target[f],f)
        audit.append(dict(frame=f,point_guards=guards,target_world_m={s:g.tolist() for s,g in goals.items()},
            fingertip_centroid_error_m={s:float(np.linalg.norm(hand(s)[0]-goals[s])) for s in active}))
    hard=sorted(set([a,a+1,a+2]+([stop-2,stop-1,stop] if i>4 else [])))
    info=dict(clip=clip,range_inclusive=[a,stop],hand_frames=chosen.tolist(),full_body_frames=hard,
            active=active,reference_frames=[0,len(q)//2,len(q)-1],visual_basis=note,
            contact_observation=[touch,last],source='Frozen JOSH/Pi3X Holosoma trajectory with inherited registration, support and prior arm edits. Imported raw arm prior at IK anchors.',
            surface_samples=len(surf),josh_table_z_m=josh_height,parametric_table_z_m=table,
            josh_geometry_sha256=sha(jpath),room_scene_sha256=sha(scene),anchors=audit,
            inherited_root_xyz_delta_m=np.median(q[:,:3]-raw[:,:3],axis=0).tolist())
    return target,armcols,limits,info

def load_generator():
    cfg=OmegaConf.load(weights/'config.yaml')
    cfg.checkpoint_dir=str(weights)
    cfg.text_encoder=None
    kw=OmegaConf.to_container(cfg,resolve=True)
    kw.pop('checkpoint_dir')
    model=instantiate_from_dict(kw,overrides={'device':'cpu'}).eval()
    assert model.fps==30
    return model

@torch.no_grad()
def generate(i,out,model,weight_sha,recheck=None):
    clip=f'clip{i:02}'
    folder=out/clip
    folder.mkdir(exist_ok=False,parents=True)
    parent=study/'fit2'/clip
    source=np.load(parent/'refined.npz')
    raw=np.load(base/'worldr5'/clip/'raw.npz')['qpos']
    track=np.load(parent/'object_world.npz')
    parts=np.load(study/'evidence'/clip/'parts.npz')
    q=source['qpos']
    print('ANCHORS',clip,flush=True)
    target,armcols,limits,info=make_targets(i,q,source,raw,read(parent/'association.json'),track,parts,read(parent/'report.json'))
    if recheck:
        previous=read(recheck/clip/'constraints.json')
        assert previous['weights_sha256']==weight_sha
        assert np.array_equal(np.load(recheck/clip/'anchors.npz')['qpos_reference'],target[info['hand_frames']])
    N=len(q);a,b=info['range_inclusive'];n=b-a+1
    sk=model.skeleton
    cv=MujocoQposConverter(sk)
    names=list(source['joint_names'])
    idx=list(range(7))+[6+names.index(k.replace('_skel','_joint')) for k in cv._mujoco_joint_including_root_list[1:]]
    assert len(set(idx))==36
    x=q[a:b+1,idx].astype('f')
    t=target[a:b+1,idx].astype('f')
    # Canonical origin of the smoothed root, preserving heading in world coordinates.
    origin=cv.qpos_to_motion_dict(x,30.)['smooth_root_pos'][0].numpy()@cv.kimodo_to_mujoco_matrix.numpy().T
    x[:,:2]-=origin[:2];t[:,:2]-=origin[:2]
    ref=cv.qpos_to_motion_dict(x,30.)
    anchors=cv.qpos_to_motion_dict(t,30.)
    ss=ref['smooth_root_pos'][:,[0,2]]
    root_heading=ref['global_root_heading']
    allframes=torch.arange(n)
    hands=torch.tensor(info['hand_frames'])-a
    fixed=torch.tensor(info['full_body_frames'])-a
    feet=torch.unique(torch.cat([allframes[::4],hands]))
    def pin(cls,frames):
        return cls(sk,frames,anchors['posed_joints'],anchors['global_rot_mats'],ss,to_crop=True)
    conditions=[Root2DConstraintSet(sk,allframes,ss,global_root_heading=root_heading),
                pin(LeftFootConstraintSet,feet),pin(RightFootConstraintSet,feet),
                pin(RightHandConstraintSet,hands)]
    if i>4:conditions.append(pin(LeftHandConstraintSet,hands))
    conditions.append(pin(FullBodyConstraintSet,fixed))
    back=cv.dict_to_qpos(ref).reshape(x.shape)
    cols=[idx.index(k) for k in armcols]
    hinge_offset=back[:,cols]-x[:,cols]
    assert abs(hinge_offset).max()<.02
    def integrate(motion,label):
        mapped=cv.dict_to_qpos(motion).reshape(x.shape)
        assert np.isfinite(mapped).all()
        # Evaluate the proposed arm channels in isolation, preserving the full
        # parent outside the window and the lower body and fingers everywhere.
        y=q.copy()
        v=mapped[:,cols].astype(float)-hinge_offset
        clipped=np.clip(v,*limits.T)
        blend=np.minimum(1,np.arange(n)/9)
        if i>4:blend=np.minimum(blend,np.arange(n)[::-1]/9)
        blend=blend*blend*(3-2*blend)
        y[a:b+1,armcols]+=(clipped-y[a:b+1,armcols])*blend[:,None]
        assert np.array_equal(y[:,:7],q[:,:7])
        connections=[sk.bone_index[side+'_wrist_yaw_skel'] for side in info['active']]
        def wrist_error(result):
            P=result['posed_joints'][hands][:,connections]
            T=anchors['posed_joints'][hands][:,connections]
            return (P-T).norm(dim=-1).numpy()
        temp=y[a:b+1,idx].astype('f')
        temp[:,:2]-=origin[:2]
        aligned=cv.qpos_to_motion_dict(temp,30.)
        wr=wrist_error(aligned)
        info[label]=dict(root_preserved=True,max_input_projection_offset_rad=float(abs(hinge_offset).max()),
            limit_clipping_frames=int((abs(clipped-v)>1e-5).any(1).sum()),max_preclip_excess_rad=float(abs(v-clipped).max()),
            mean_wrist_target_error_m=float(wr.mean()),max_wrist_target_error_m=float(wr.max()),
            mean_parent_wrist_target_error_m=float(wrist_error(ref).mean()),
            max_adjustment_rad=float(abs(y-q).max()),window_frames=n)
        # Measure the original proposal with its own root, torso and unprojected
        # rotations, before mapping back to G1 hinge angles and blending.
        _,native_fk,_=sk.fk(motion['local_rot_mats'],motion['root_positions'])
        P=native_fk.reshape(n,-1,3)[hands][:,connections]
        T=anchors['posed_joints'][hands][:,connections]
        native_error=(P-T).norm(dim=-1)
        shift=(motion['root_positions'].reshape(n,3)-ref['root_positions']).norm(dim=-1)
        info[label].update(native_fk_target_error_m=float(native_error.mean()),
                           native_peak_root_delta_m=float(shift.max()),
                           wrist_samples=int(wr.size),
                           projected_shoulder_elbow_max_delta_rad=float(abs(y[a:b+1,armcols.reshape(-1,7)[:,:4].ravel()]-
                                          q[a:b+1,armcols.reshape(-1,7)[:,:4].ravel()]).max()))
        if recheck:
            prev=np.load(recheck/clip/(label+'.npz'))['qpos']
            diff=float(abs(y-prev).max())
            assert diff<1e-5,diff
            info[label]['repeat_peak_qpos_difference']=diff
        else:
            np.savez(folder/(label+'.npz'),qpos=y,time=source['time'],joint_names=names)
        print('RESULT',clip,label,info[label],flush=True)
    info.update(method='Same selected wrist, foot, full-body and horizontal root constraints. Only active shoulder, elbow and wrist channels are integrated. Nine-frame smoothstep at cut boundaries, native joint limits. No finger editing.',
                seed=62700+i,ddim_steps=30,guidance=[0.,2.],text='No prompt. Zero features and empty mask via the original sampler.',
                checkpoint='nvidia/Kimodo-G1-RP-v1@3020ad8c419c244e0429d360163730c63c4ed011',weights_sha256=weight_sha,
                input_sha256={str(p):sha(p) for p in [parent/'refined.npz',parent/'object_world.npz',parent/'association.json',base/'worldr5'/clip/'raw.npz',Path(__file__)]})
    if not recheck:
        np.savez(folder/'anchors.npz',frames=info['hand_frames'],qpos_reference=target[info['hand_frames']],root_xz=ss.numpy(),
                 foot_frames=feet.numpy()+a,root_horiz_offset=origin[:2])
    corr=post_process_motion(ref['local_rot_mats'][None],ref['root_positions'][None],ref['foot_contacts'][None].float(),sk,conditions)
    integrate(corr,'correction')
    (folder/'constraints.json').write_text(json.dumps(info,indent=2))
    observed,mask=model.motion_rep.create_conditions_from_constraints_batched(conditions,torch.tensor([n]),True,'cpu')
    first=torch.atan2(root_heading[0,1],root_heading[0,0]).reshape(1)
    torch.manual_seed(info['seed'])
    print('SAMPLING',clip,n,int(mask.sum()),flush=True)
    sample=model._generate([''],n,info['ddim_steps'],torch.ones((1,n),dtype=torch.bool),first,mask,observed,
        cfg_weight=info['guidance'],text_feat=torch.zeros(1,1,4096),text_pad_mask=torch.zeros(1,1,dtype=torch.bool),cfg_type='separated')
    generated=model.motion_rep.inverse(sample,is_normalized=True,return_numpy=False)
    integrate(generated,'diffusion')
    info['complete']=True
    (folder/'constraints.json').write_text(json.dumps(info,indent=2))

if __name__=='__main__':
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    model=load_generator()
    weight_sha=sha(weights/'model.safetensors')
    print('G1_READY',weight_sha,flush=True)
    recheck=base/sys.argv[3] if sys.argv[2]=='--recheck' else None
    for index in map(int,sys.argv[4:] if recheck else sys.argv[2:]):
        generate(index,base/sys.argv[1],model,weight_sha,recheck)
    print('METHODS_COMPLETE',flush=True)
