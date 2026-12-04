"""DreamControl hands and continuous semantic/contact reconstruction candidate.

The user permits alternative trajectories/grasps that preserve the demonstrated
task. Object image evidence, body priors, articulation and nonpenetration are
optimized together; no object is welded to a hand and no action phases are used.
"""
import argparse,copy,json,shutil
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

ROOT=Path.home()/'kevin'
BASE=ROOT/'eval_videos'
MODEL=Path(__file__).resolve().parents[1]/'Sim2Real/resources/robots/g1_description/g1_29dof_with_hand.xml'
OUT=BASE/'demo_reconstruction_v12_dreamcontrol_continuous'

def write(p,x):p.write_text(json.dumps(x,indent=2))
def kin(m,d):
    mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d);mujoco.mj_collision(m,d)
def belongs(m,b,ancestor):
    while b:
        if b==ancestor:return True
        b=int(m.body_parentid[b])
    return False

def prepare(c):
    src=BASE/f'demo_reconstruction_v12_review2/clip{c:02d}';dst=OUT/src.name
    dst.mkdir(parents=True,exist_ok=False)
    for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz']:
        shutil.copy2(src/name,dst/name)
    (dst/'environment').symlink_to(src/'environment',target_is_directory=True)
    tree=ET.parse(dst/'scene.xml');root=tree.getroot();donor=ET.parse(MODEL).getroot()
    meshes={x.get('name'):x for x in donor.find('asset').findall('mesh')}
    oldnames=set();added=[]
    for side in ['left','right']:
        name=side+'_wrist_yaw_link'
        old=next(x for x in root.iter('body') if x.get('name')==name)
        new=next(x for x in donor.iter('body') if x.get('name')==name)
        assert np.allclose(np.fromstring(old.get('pos'),sep=' '),np.fromstring(new.get('pos'),sep=' '))
        for e in list(old):
            if e.tag in ['geom','body']:
                oldnames.update(g.get('name') for g in e.iter('geom'));old.remove(e)
        for e in new:
            if e.tag not in ['geom','body']:continue
            item=copy.deepcopy(e)
            for g in item.iter('geom'):
                mesh=g.get('mesh')
                if mesh:
                    assetname='dc_'+mesh;g.set('mesh',assetname)
                    if assetname not in added:
                        a=copy.deepcopy(meshes[mesh]);a.set('name',assetname);a.set('file',str(MODEL.parent/'meshes'/a.get('file')));root.find('asset').append(a);added.append(assetname)
                g.set('name',f'dc_{side}_geom_{len(list(old.iter("geom")))}_{len(added)}_{id(g)}')
            old.append(item)
    # Stable names, independent of interpreter addresses.
    for i,g in enumerate(root.iter('geom')):
        if g.get('name','').startswith('dc_'):g.set('name',f'dc_geom_{i}')
    oldnames.discard(None)
    bodynames={e.get('name') for e in root.iter('body')}
    contact=root.find('contact')
    if contact is not None:
        for e in list(contact):
            if e.get('geom1') in oldnames or e.get('geom2') in oldnames or any(e.get(k) is not None and e.get(k) not in bodynames for k in ['body1','body2']):contact.remove(e)
    tree.write(dst/'scene.xml',encoding='unicode')
    model=mujoco.MjModel.from_xml_path(str(dst/'scene.xml'));old=dict(np.load(src/'g1_motion.npz'))
    q=np.tile(model.qpos0,(len(old['qpos']),1));q[:,:7]=old['qpos'][:,:7]
    names=list(old['joint_names'])
    for j,name in enumerate(names):
        ji=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,str(name));assert ji>=0
        q[:,model.jnt_qposadr[ji]]=old['qpos'][:,7+j]
    fingers=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,j) for j in range(model.njnt) if '_hand_' in (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,j) or '')]
    assert len(fingers)==14 and model.nq==50,(fingers,model.nq)
    old['qpos']=q
    write(dst/'hand_model.json',dict(source=str(MODEL),finger_joint_names=fingers,finger_dofs=14,body_dofs=29,source_joint_limits_preserved=True,method='Transplant DreamControl wrist visuals and articulated hand trees; retain body and scene'))
    return dst,model,old

def fit(c,dst,m,motion):
    import torch
    torch.set_num_threads(2)
    meta=json.loads((dst/'retarget_receipt.json').read_text());scene=json.loads((dst/'scene_parameters.json').read_text())
    obj=dict(np.load(dst/'object_motion.npz'));observed=obj['position'].copy();n=len(observed)
    detector=torch.load(BASE/f'demo_reconstruction/clip{c:02d}/preprocess/vitpose.pt',map_location='cpu').numpy()
    track=json.loads((BASE/f'demo_interaction_review/clip{c:02d}/tracking.json').read_text());boxes=np.array(track['boxes_xywh']);quality=np.array(track['confidence'])
    wrists=detector[:,[9,10],:2];gap=np.maximum(np.maximum(boxes[:,None,:2]-wrists,wrists-boxes[:,None,:2]-boxes[:,None,2:]),0)
    strength=np.exp(-np.sum(gap**2,axis=-1)/(2*np.maximum(boxes[:,3:4]*.3,12)**2))*detector[:,[9,10],2]**2*quality[:,None]
    strength=gaussian_filter1d(strength,3,axis=0)
    if c<5:strength[:,0]=0
    m.opt.disableflags=0;d=mujoco.MjData(m)
    pelvis=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'pelvis');oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object')
    wristsid=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,s+'_wrist_yaw_link') for s in ['left','right']]
    feet=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,s+'_ankle_roll_link') for s in ['left','right']]
    torso=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'torso_link')
    isrobot=[belongs(m,int(b),pelvis) for b in m.geom_bodyid]
    nv=m.nv;dim=nv+3;j1=np.zeros((3,nv));j2=j1.copy();jr=j1.copy();prior=np.zeros(nv)
    finger=[]
    for j in range(m.njnt):
        name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) or ''
        if '_hand_' in name:
            side=0 if name.startswith('left') else 1;sign=-1 if side==0 else 1
            closed=(0. if 'thumb_0' in name else -sign*np.pi/3 if 'thumb_1' in name else -sign*np.pi/2 if 'thumb_2' in name else sign*np.pi/2)
            finger.append((j,side,float(np.clip(closed,*m.jnt_range[j]))))
    initial=motion['qpos'].copy();result=[];opos=[];frames=[];prev=initial[0].copy()
    C=np.array(meta['camera_position']);R=np.array(meta['camera_to_robotworld_rotation']);K=np.array(meta['camera_intrinsics'])
    # Calibrate initial object depth to its observed support; retain the source
    # image ray. Later depth is free to clear the floor/table without image shifts.
    half=scene['object']['height']/2;seed=track['seed_frame'];support=scene['table']['height'] if c<3 else 0.
    factor=(support+half-C[2])/(observed[seed,2]-C[2]);observed=C+(observed-C)*factor
    def bound_pose(pose, previous):
        # Bounds apply to the whole frame update, not each solver iteration.
        if previous is not None:
            velocity=np.zeros(nv)
            mujoco.mj_differentiatePos(m,velocity,1.,previous,pose)
            limits=np.full(nv,np.deg2rad(5.))
            limits[:3]=.025
            for j,_,_ in finger:limits[m.jnt_dofadr[j]]=np.deg2rad(8.)
            velocity=np.clip(velocity,-limits,limits)
            pose[:]=previous
            mujoco.mj_integratePos(m,pose,velocity,1.)
        for j in range(m.njnt):
            if m.jnt_limited[j]:
                a=m.jnt_qposadr[j];pose[a]=np.clip(pose[a],*m.jnt_range[j])
    def penetration_cost():
        depths=[max(0.,.001-float(x.dist)) for x in d.contact
                if isrobot[x.geom1] or isrobot[x.geom2] or
                m.geom_bodyid[x.geom1]==oid or m.geom_bodyid[x.geom2]==oid]
        return sum(x*x for x in depths),max(depths,default=0.)
    for f,q in enumerate(initial):
        d.qpos[:]=q;d.mocap_pos[0]=observed[f];d.mocap_quat[0]=obj['quaternion_wxyz'][f];kin(m,d)
        footpos=d.xpos[feet].copy();footrot=d.xmat[feet].reshape(2,3,3).copy();bodyrot=d.xmat[torso].reshape(3,3).copy()
        priorwrists=d.xpos[wristsid].copy()
        if f:
            mujoco.mj_differentiatePos(m,prior,1.,initial[f-1],prev);mujoco.mj_integratePos(m,d.qpos,prior,.65)
            d.mocap_pos[0]+=.65*(opos[-1]-observed[f-1])
        bound_pose(d.qpos,prev if f else None)
        for it in range(65):
            kin(m,d);rows=[];rhs=[]
            def point(b,p,target,w,object_target=False):
                mujoco.mj_jac(m,d,j1,None,p,b);J=np.zeros((3,dim));J[:,:nv]=j1
                if object_target:J[:,nv:]=-np.eye(3)
                rows.extend(J*w);rhs.extend((target-p)*w)
            for k,b in enumerate(feet):
                point(b,d.xpos[b],footpos[k],12)
                mujoco.mj_jac(m,d,None,jr,d.xpos[b],b);J=np.zeros((3,dim));J[:,:nv]=jr;rows.extend(J*2);rhs.extend(Rotation.from_matrix(footrot[k]@d.xmat[b].reshape(3,3).T).as_rotvec()*2)
            for s,b in enumerate(wristsid):
                a=float(strength[f,s]);point(b,d.xpos[b],priorwrists[s],1.5*(1-a)+.3)
                # A geometric grip centre, not a hand/object weld. Collision
                # constraints and finger limits can prevent this target fitting.
                local=np.array([.115,(-1 if s==0 else 1)*.045,0.])
                grip=d.xpos[b]+d.xmat[b].reshape(3,3)@local
                target=d.mocap_pos[0].copy()
                if c>=5:
                    # Bimanual grasp at the crate's opposing upper side rails.
                    direction=priorwrists[s]-observed[f];direction[2]=0;direction/=max(np.linalg.norm(direction),1e-8)
                    target+=direction*scene['object']['dimensions'][0]*.5;target[2]+=.35*scene['object']['height']
                point(b,grip,target,6*a,True)
            mujoco.mj_jac(m,d,None,jr,d.xpos[torso],torso);J=np.zeros((3,dim));J[:,:nv]=jr;rows.extend(J*.35);rhs.extend(Rotation.from_matrix(bodyrot@d.xmat[torso].reshape(3,3).T).as_rotvec()*.35)
            for j,s,closed in finger:
                row=np.zeros(dim);row[m.jnt_dofadr[j]]=.12;rows.append(row);rhs.append((closed*strength[f,s]-d.qpos[m.jnt_qposadr[j]])*.12)
            # Preserve image ray strongly, permit depth to resolve geometry.
            ray=observed[f]-C;ray/=np.linalg.norm(ray);P=np.eye(3)-np.outer(ray,ray)
            J=np.zeros((3,dim));J[:,nv:]=P*10+np.outer(ray,ray)*.7;rows.extend(J);rhs.extend(J[:,nv:]@(observed[f]-d.mocap_pos[0]))
            for contact in d.contact:
                if contact.dist>=.001:continue
                a,b=contact.geom1,contact.geom2;b1=int(m.geom_bodyid[a]);b2=int(m.geom_bodyid[b])
                if not(isrobot[a] or isrobot[b] or b1==oid or b2==oid):continue
                mujoco.mj_jac(m,d,j1,None,contact.pos,b1);mujoco.mj_jac(m,d,j2,None,contact.pos,b2)
                normal=np.array(contact.frame[:3]);row=np.r_[normal@(j2-j1),normal*((b2==oid)-(b1==oid))]
                if np.linalg.norm(row)>1e-8:rows.append(row*40);rhs.append((.001-contact.dist)*40)
            J=np.array(rows);e=np.array(rhs);reg=np.eye(dim)*.02
            mujoco.mj_differentiatePos(m,prior,1.,d.qpos,q)
            targetprior=np.r_[prior,observed[f]-d.mocap_pos[0]]
            delta=np.linalg.solve(J.T@J+reg,J.T@e+reg@targetprior)
            delta[:3]=np.clip(delta[:3],-.01,.01);delta[3:nv]=np.clip(delta[3:nv],-.045,.045);delta[nv:]=np.clip(delta[nv:],-.01,.01)
            # Reject steps that create a larger geometric penetration. Re-query
            # nonlinear contact geometry at every candidate; a linearized normal
            # alone is not a certificate of collision improvement.
            before_q=d.qpos.copy();before_o=d.mocap_pos[0].copy()
            before_cost,before_max=penetration_cost()
            accepted=False
            for scale in [.7,.35,.175,.0875,.04375]:
                d.qpos[:]=before_q;d.mocap_pos[0]=before_o
                mujoco.mj_integratePos(m,d.qpos,delta[:nv],scale)
                bound_pose(d.qpos,prev if f else None)
                d.mocap_pos[0]+=delta[nv:]*scale
                if f:d.mocap_pos[0]=np.clip(d.mocap_pos[0],opos[-1]-.025,opos[-1]+.025)
                kin(m,d);cost,maximum=penetration_cost()
                if cost<=before_cost+1e-8 and maximum<=before_max+1e-5:
                    accepted=True;break
            if not accepted:
                d.qpos[:]=before_q;d.mocap_pos[0]=before_o
                break
        kin(m,d);result.append(d.qpos.copy());opos.append(d.mocap_pos[0].copy());prev=d.qpos.copy()
        cs=[x for x in d.contact if x.dist<-.001 and (isrobot[x.geom1] or isrobot[x.geom2] or m.geom_bodyid[x.geom1]==oid or m.geom_bodyid[x.geom2]==oid)]
        frames.append(dict(frame=f,max_penetration_m=max([-float(x.dist) for x in cs],default=0),contacts_over_1mm=len(cs)))
        if f%30==0:print('FIT',c,f,frames[-1],flush=True)
    q=np.array(result);positions=[]
    for f,pose in enumerate(q):
        d.qpos[:]=pose;d.mocap_pos[0]=opos[f];kin(m,d);positions.append(d.xpos.copy())
    motion.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:],joint_names=np.array([mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) for j in range(1,m.njnt)]),body_positions=np.array(positions),body_names=np.array([mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,j) or 'world' for j in range(m.nbody)]))
    obj['position']=np.array(opos);np.savez(dst/'g1_motion.npz',**motion);np.savez(dst/'object_motion.npz',**obj)
    write(dst/'contact_fit.json',dict(complete=True,frames=frames,max_penetration_m=max(x['max_penetration_m'] for x in frames),frames_over_5mm=sum(x['max_penetration_m']>.005 for x in frames),physical_grasp_validated=False,scope='Kinematic constrained candidate, no welds; force closure/dynamics not established',hand_activation='Continuous source wrist/object proximity and tracking confidence; no phase labels'))
    print('FIT_COMPLETE',c,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--clip',type=int,required=True);a=p.parse_args()
    OUT.mkdir(exist_ok=True);shutil.copy2(BASE/'demo_reconstruction_v12_review2/shared_scene.json',OUT/'shared_scene.json')
    dst,m,motion=prepare(a.clip);fit(a.clip,dst,m,motion)
