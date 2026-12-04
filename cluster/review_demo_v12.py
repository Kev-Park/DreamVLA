"""Evidence-preserving v12 review candidate; never manufacture a successful grasp.

Restore pre-collision human/robot motion, track the object independently, and
repair disconnected furniture. All inferred geometry remains labelled as such.
No learned model, phase labels, finger animation, or task-success claim is added.
"""
import json
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

ROOT=Path.home()/'kevin'
BASE=ROOT/'eval_videos'
OUT=BASE/'demo_reconstruction_v12_review2'

def text(x):return ' '.join(map(str,np.asarray(x).ravel()))
def dump(p,x):p.write_text(json.dumps(x,indent=2))

def refine_reach(model, motion):
    """Bounded body IK against the original dense human path, never the object.

    Feet and torso orientation stay anchored. A failed reach remains a reported
    residual rather than becoming an invented hand/object attachment.
    """
    from retarget_demo_g1 import MAP
    data=mujoco.MjData(model);initial=motion['qpos'].copy()
    ids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,n) for _,n,_ in MAP]
    orient=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,n) for n in ['pelvis','torso_link','left_ankle_roll_link','right_ankle_roll_link']]
    indices=[j for j,_,_ in MAP];weights=np.array([.5,.7,.7,8,8,.7,.7,2,2,8,8])
    jac=np.zeros((3,model.nv));rotjac=np.zeros_like(jac);diff=np.zeros(model.nv)
    bounds=np.r_[np.full(3,.10),np.full(3,np.deg2rad(15)),np.full(model.nv-6,np.deg2rad(35))]
    corrections=[];before=[]
    for f,q in enumerate(initial):
        data.qpos[:]=q;mujoco.mj_forward(model,data)
        target=motion['target_joints_zup'][f,indices].copy();target[3:5]=data.xpos[np.array(ids)[3:5]]
        rotations=data.xmat[orient].reshape(-1,3,3).copy()
        before.append(np.linalg.norm(target[-2:]-data.xpos[ids[-2:]],axis=1))
        for _ in range(25):
            mujoco.mj_forward(model,data);J=[];err=[]
            for bi,t,w in zip(ids,target,weights):
                mujoco.mj_jacBody(model,data,jac,None,bi);J.append(jac.copy()*w);err.append((t-data.xpos[bi])*w)
            for bi,t,w in zip(orient,rotations,[.5,.4,2.,2.]):
                mujoco.mj_jacBody(model,data,None,rotjac,bi);J.append(rotjac.copy()*w);err.append(Rotation.from_matrix(t@data.xmat[bi].reshape(3,3).T).as_rotvec()*w)
            J=np.concatenate(J);err=np.concatenate(err)
            mujoco.mj_differentiatePos(model,diff,1.,data.qpos,q)
            delta=np.linalg.solve(J.T@J+np.eye(model.nv)*.05,J.T@err+.02*diff)
            mujoco.mj_integratePos(model,data.qpos,np.clip(delta,-.06,.06),1.)
            mujoco.mj_differentiatePos(model,diff,1.,q,data.qpos)
            data.qpos[:]=q;mujoco.mj_integratePos(model,data.qpos,np.clip(diff,-bounds,bounds),1.)
            for ji in range(model.njnt):
                if model.jnt_limited[ji]:
                    a=model.jnt_qposadr[ji];data.qpos[a]=np.clip(data.qpos[a],*model.jnt_range[ji])
        mujoco.mj_differentiatePos(model,diff,1.,q,data.qpos);corrections.append(diff.copy())
    corrections=gaussian_filter1d(np.array(corrections),2,axis=0)
    result=[];positions=[];after=[]
    for f,(q,delta) in enumerate(zip(initial,corrections)):
        data.qpos[:]=q;mujoco.mj_integratePos(model,data.qpos,delta,1.);mujoco.mj_forward(model,data)
        result.append(data.qpos.copy());positions.append(data.xpos.copy())
        after.append(np.linalg.norm(motion['target_joints_zup'][f,[20,21]]-data.xpos[ids[-2:]],axis=1))
    result=np.array(result)
    motion.update(qpos=result,root_translation=result[:,:3],root_quaternion_wxyz=result[:,3:7],joint_positions=result[:,7:],body_positions=np.array(positions))
    return dict(wrist_target_mean_cm_before=float(np.mean(before)*100),wrist_target_mean_cm_after=float(np.mean(after)*100),max_hinge_frame_delta_degrees=float(np.max(np.abs(np.diff(result[:,7:],axis=0)))*180/np.pi),method='Dense original human wrist/elbow targets; anchored feet and torso orientation; bounded smooth correction; no object attraction',collision_validated=False)

def run(clip):
    src=BASE/f'demo_reconstruction_v12/clip{clip:02d}'
    dest=OUT/src.name;dest.mkdir(parents=True,exist_ok=False)
    for name in ['scene.xml','scene_parameters.json','scene_inventory.json','retarget_receipt.json','g1_articulated.xml','human_parameters.npz','g1_motion.npz','object_motion.npz']:
        shutil.copy2(src/name,dest/name)
    (dest/'environment').symlink_to(src/'environment',target_is_directory=True)
    # v3 and v12 share the same world coordinates and camera calibration.
    earlier=BASE/f'demo_reconstruction_v3/{src.name}'
    meta=json.loads((src/'retarget_receipt.json').read_text())
    prior_meta=json.loads((earlier/'retarget_receipt.json').read_text())
    for key in ['camera_position','camera_to_robotworld_rotation','human_to_robot_scale']:
        assert np.allclose(meta[key],prior_meta[key])
    for name in ['human_parameters.npz','g1_motion.npz']:
        shutil.copy2(earlier/name,dest/name)
    scene=json.loads((dest/'scene_parameters.json').read_text())
    tree=ET.parse(dest/'scene.xml');root=tree.getroot();world=root.find('worldbody')
    table=world.find("body[@name='demo_table']")
    removed=[]
    for parent in root.iter():
        for e in list(parent):
            if e.tag=='geom' and e.get('name','').startswith('v6_detail_table_'):
                removed.append(e.get('name'));parent.remove(e)
    contact=root.find('contact')
    if contact is not None:
        for pair in list(contact):
            if pair.get('geom1') in removed or pair.get('geom2') in removed:contact.remove(pair)
    # Furniture supports are authored in the table body's frame and terminate
    # inside actual leg/top solids, not at independently guessed world points.
    h=scene['table']['height'];connections=[]
    for j in range(2):
        legs=[table.find(f"geom[@name='table_leg_{i}_{j}']") for i in range(2)]
        a,b=[np.fromstring(g.get('pos'),sep=' ') for g in legs]
        a[2]=b[2]=h*.30
        ET.SubElement(table,'geom',name=f'review_lower_rail_{j}',type='capsule',fromto=text([a,b]),size='.018',rgba='.07 .075 .075 1',group='2')
        for i,p in enumerate([a,b]):
            q=p.copy();q[0]*=.55;q[2]=h-.024
            ET.SubElement(table,'geom',name=f'review_brace_{j}_{i}',type='capsule',fromto=text([p,q]),size='.01',rgba='.58 .12 .08 1',group='2')
            connections.append(dict(part=f'brace_{j}_{i}',lower='leg/rail intersection',upper='table underside',start=p.tolist(),end=q.tolist()))
    # Inferred lifting harness: connect the existing hook to two shoulder/back
    # anchor points on the static robot mesh. This is visual rigging, not a
    # mechanically load-tested hoist or a measured reconstruction.
    asset=root.find('asset');meshes={m.get('name'):m for m in asset.findall('mesh')}
    def vertices(name):
        path=Path(meshes[name].get('file'))
        if not path.is_absolute():path=src/path
        return np.array([list(map(float,l.split()[1:4])) for l in path.read_text().splitlines() if l.startswith('v ')])
    stand=world.find("body[@name='v12_mobile_stand']")
    hook=stand.find("geom[@name='v12_hook']")
    if hook is not None:
        # Use upper central vertices for an explicitly inferred harness.
        params=json.loads((src/'environment/parameters.json').read_text())
        centre=np.array(params['background_robot']['ground_position']);s=params['background_robot']['scale']
        verts=np.concatenate([vertices(n) for n in meshes if n.startswith('env_background_robot_')])
        z0,z1=np.min(verts[:,2]),np.max(verts[:,2]);z=z0+.72*(z1-z0)
        band=verts[np.abs(verts[:,2]-z)<.025*s]
        assert len(band)>0
        centre=band.mean(0);yaw=params['background_robot']['yaw'];side=np.array([-np.sin(yaw),np.cos(yaw),0.])
        # A projected hook pixel alone previously put the hook several metres
        # in front of the robot. Place it above the supported assembly in 3D.
        jib=stand.find("geom[@name='v12_jib']")
        cable=stand.find("geom[@name='v12_cable']")
        oldjib=np.fromstring(jib.get('fromto'),sep=' ')
        overhead=centre.copy();overhead[2]=max(oldjib[2],z1+.25*s)
        hooktop=centre.copy();hooktop[2]=z1+.10*s
        start=hooktop.copy();start[2]-=.06*s
        jib.set('fromto',text([oldjib[:3],overhead]))
        cable.set('fromto',text([overhead,hooktop]))
        hook.set('fromto',text([hooktop,start]))
        assert np.linalg.norm(start-centre)<.5*s
        for sign in [-1,1]:
            target=centre+sign*.09*s*side
            ET.SubElement(stand,'geom',name=f'review_harness_{sign}',type='capsule',fromto=text([start,target]),size='.009',rgba='.65 .14 .07 1',group='2')
    tree.write(dest/'scene.xml',encoding='unicode')
    track=json.loads((BASE/f'demo_interaction_review/{src.name}/tracking.json').read_text())
    boxes=np.array(track['boxes_xywh']);confidence=np.array(track['confidence']);seed=track['seed_frame']
    K=np.array(meta['camera_intrinsics']);R=np.array(meta['camera_to_robotworld_rotation']);C=np.array(meta['camera_position'])
    initial=np.array(scene['object']['initial_center']);initial_depth=((initial-C)@R)[2]
    # Interpolate uncertain optical-flow samples; no wrist location enters this.
    good=(confidence>.5)&np.isfinite(boxes).all(1)
    assert good.sum()>len(good)*.5
    for col in range(4):boxes[:,col]=np.interp(np.arange(len(boxes)),np.flatnonzero(good),boxes[good,col])
    boxes=gaussian_filter1d(boxes,1,axis=0)
    depth=initial_depth*boxes[seed,3]/np.maximum(boxes[:,3],1)
    rays=np.c_[boxes[:,:2]+boxes[:,2:]/2,np.ones(len(boxes))]@np.linalg.inv(K).T
    positions=(rays*depth[:,None])@R.T+C
    obj=dict(np.load(src/'object_motion.npz'));obj['position']=positions
    np.savez(dest/'object_motion.npz',**obj)
    motion=dict(np.load(dest/'g1_motion.npz'));model=mujoco.MjModel.from_xml_path(str(dest/'scene.xml'));data=mujoco.MjData(model)
    reach=refine_reach(model,motion);np.savez(dest/'g1_motion.npz',**motion)
    dump(dest/'reach_fit.json',reach)
    model.opt.disableflags &= ~(int(mujoco.mjtDisableBit.mjDSBL_CONTACT)|int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT))
    objid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'demo_object')
    wristids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,n) for n in ['left_wrist_yaw_link','right_wrist_yaw_link']]
    distances=[];penetrations=[]
    for f,q in enumerate(motion['qpos']):
        data.qpos[:]=q;data.mocap_pos[0]=positions[f];data.mocap_quat[0]=obj['quaternion_wxyz'][f]
        # Kinematic collision queries include static/mocap pairs; do not invoke
        # the dynamics constraint solver on these explicit review-only pairs.
        mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data);mujoco.mj_collision(model,data)
        distances.append(np.linalg.norm(data.xpos[wristids]-positions[f],axis=1).tolist())
        penetrations.append(max([-c.dist for c in data.contact if model.geom_bodyid[c.geom1]==objid or model.geom_bodyid[c.geom2]==objid],default=0.))
    # Do not conceal failed contact by snapping the object or rerouting an arm.
    scene['object']['trajectory_method']='Independent bidirectional image track with size-derived depth; no wrist attachment'
    scene['contacts']={'grasp_validated':False,'reason':'No articulated fingers; image proximity is not a physical grasp'}
    dump(dest/'scene_parameters.json',scene)
    dump(dest/'review_changes.json',dict(clip=clip,human_source=str(earlier),robot_source=str(earlier),object_source='image tracking',removed_disconnected_parts=removed,table_connections=connections,background_harness='Inferred, not measured or load tested',object_tracking_interpolated_frames=int((~good).sum()),object_max_penetration_m=float(max(penetrations)),wrist_to_object_center_m=distances,object_penetration_m=penetrations,status='Diagnostic candidate; physical grasp and collision clearance NOT validated',finger_dofs=0))
    print('REVIEW_CANDIDATE',clip,flush=True)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    shutil.copy2(BASE/'demo_reconstruction_v12/shared_scene.json',OUT/'shared_scene.json')
    for clip in range(1,7):run(clip)
