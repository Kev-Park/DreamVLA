"""Continuous, evidence-weighted contact fitting; no action phase labels.

Isolated v9 candidate. CPU-only SMPL fitting and G1 IK preserve v8 and the room.
Image boxes are uncertain observations, not grasp labels or ground truth depth.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from retarget_demo_g1 import MAP
from refine_demo_scene_v4 import collision_model, contacts
from refine_demo_human_collisions import PARTS, ADJACENT

ROOT = Path.home() / 'kevin'
OUT = ROOT / 'eval_videos/demo_reconstruction_v9'


def dump(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def prepare(clip):
    source = ROOT / f'eval_videos/demo_reconstruction_v8/clip{clip:02d}'
    dest = OUT / f'clip{clip:02d}'
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'contact_fit.json').exists():
        raise RuntimeError('Existing candidate must be reviewed before replacement')
    for name in ['human_parameters.npz', 'g1_motion.npz', 'object_motion.npz',
                 'retarget_receipt.json', 'scene_parameters.json', 'scene.xml',
                 'g1_articulated.xml', 'scene_inventory.json']:
        shutil.copy2(source / name, dest / name)
    # Immutable appearance assets are shared. Never write through this symlink.
    if not (dest / 'environment').exists():
        (dest / 'environment').symlink_to(source / 'environment', target_is_directory=True)
    return dest


def evidence(clip, folder, torch):
    meta = json.loads((folder / 'retarget_receipt.json').read_text())
    scene = json.loads((folder / 'scene_parameters.json').read_text())
    track = json.loads((ROOT / f'eval_videos/demo_interaction_review/clip{clip:02d}/tracking.json').read_text())
    detector = torch.load(ROOT / f'eval_videos/demo_reconstruction/clip{clip:02d}/preprocess/vitpose.pt', map_location='cpu').numpy()
    boxes = np.asarray(track['boxes_xywh']); quality = np.asarray(track['confidence'])
    centers = boxes[:, :2] + boxes[:, 2:] / 2
    K = np.asarray(meta['camera_intrinsics']); R = np.asarray(meta['camera_to_robotworld_rotation']); C = np.asarray(meta['camera_position'])
    initial = np.asarray(scene['object']['initial_center'])
    initial_depth = ((initial - C) @ R)[2]
    # Relative image size supplies depth evidence; the known initial support
    # anchors metric scale. Upright orientation is retained, explicitly uncertain.
    seed = track['seed_frame']
    depth = initial_depth * boxes[seed, 3] / np.maximum(boxes[:, 3], 1)
    depth = gaussian_filter1d(depth, 3)
    rays = np.c_[centers, np.ones(len(centers))] @ np.linalg.inv(K).T
    positions = (rays * depth[:, None]) @ R.T + C
    # Correct seed center bias caused by asymmetric boxes without changing camera.
    positions += initial - positions[seed]
    positions = gaussian_filter1d(positions, 2, axis=0)
    obj = scene['object']; half = np.array([obj['radius'], obj['radius'], obj['height']/2]) if obj['type']=='bottle' else np.asarray(obj['dimensions'])/2
    positions[:, 2] = np.maximum(positions[:, 2], half[2])
    # Continuous point-to-image-box distance, independently for both hands.
    wrists = detector[:, [9, 10], :2]
    lo = boxes[:, None, :2]; hi = lo + boxes[:, None, 2:]
    gap = np.maximum(np.maximum(lo-wrists, wrists-hi), 0)
    normalized = np.linalg.norm(gap, axis=-1) / np.maximum(boxes[:, 3:4]*.3, 12)
    confidence = detector[:, [9, 10], 2].clip(0, 1)
    weights = np.exp(-normalized**2/2)*confidence**2*quality[:, None]
    # Reject proximity caused by a stationary hand overlapping a moving object
    # in the image. This is local motion evidence, not an assigned contact phase.
    wrist_velocity=gaussian_filter1d(np.gradient(wrists,axis=0),2,axis=0)
    object_velocity=gaussian_filter1d(np.gradient(centers,axis=0),2,axis=0)
    mismatch=np.linalg.norm(wrist_velocity-object_velocity[:,None],axis=-1)
    weights*=np.exp(-.5*(mismatch/4.)**2)
    weights = gaussian_filter1d(weights, 2, axis=0)
    positions, depth_audit = clear_object_depth(folder, positions, C)
    # No selected grasp hand, phase labels, or event-time overrides.
    np.savez(folder/'interaction_evidence.npz', object_position=positions,
             hand_weight=weights, object_confidence=quality, boxes_xywh=boxes,
             detector=detector, object_half_extent=half)
    dump(folder/'object_depth_clearance.json',depth_audit)
    return meta, scene, positions, half, weights, detector, track


def clear_object_depth(folder, positions, camera):
    """Search only along viewing rays, so clearance does not move image evidence."""
    model=collision_model(folder);data=mujoco.MjData(model)
    obj=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'demo_object')
    pelvis=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'pelvis')
    def under(body,ancestor):
        while body:
            if body==ancestor:return True
            body=int(model.body_parentid[body])
        return False
    robot={g for g in range(model.ngeom) if under(int(model.geom_bodyid[g]),pelvis)}
    moving={g for g in range(model.ngeom) if under(int(model.geom_bodyid[g]),obj)}
    def depth(position):
        data.mocap_pos[0]=position
        return max([-c.dist for c in contacts(model,data)
                    if (c.geom1 in moving or c.geom2 in moving) and c.geom1 not in robot and c.geom2 not in robot],default=0.)
    result=[];changes=[];after=[];previous=0.
    for position in positions:
        ray=position-camera;ray/=np.linalg.norm(ray)
        options=[]
        for offset in np.linspace(-.8,.8,81):
            candidate=position+offset*ray;penetration=depth(candidate)
            cost=offset**2+.5*(offset-previous)**2+1e5*penetration**2
            options.append((cost,offset,candidate,penetration))
        _,previous,best,penetration=min(options,key=lambda x:x[0])
        result.append(best);changes.append(previous);after.append(penetration)
    return np.asarray(result),dict(method='Per-frame image-ray depth search with temporal depth-offset prior and static-scene nonpenetration penalty',
        max_depth_adjustment_m=float(np.max(np.abs(changes))),depth_adjustments_m=changes,
        max_remaining_penetration_m=float(max(after)),review_required=True)


def fit_human(folder, meta, scene, objects, half, hand_weights, detector, torch):
    from hmr4d.utils.body_model.smplx_lite import SmplxLiteSmplN24, SmplxLiteCoco17
    old = dict(np.load(folder/'human_parameters.npz'))
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32)
    body = SmplxLiteSmplN24().eval(); coco = SmplxLiteCoco17().eval()
    params = {k: tensor(old['incam_'+k]).clone() for k in ['body_pose','global_orient','transl','betas']}
    prior = {k:v.clone() for k,v in params.items()}
    for k in ['body_pose','global_orient','transl']: params[k].requires_grad_(True)
    R=tensor(meta['camera_to_robotworld_rotation']); C=tensor(meta['camera_position']); scale=meta['human_to_robot_scale']
    obj=tensor(objects); extent=tensor(half); hw=tensor(hand_weights)
    wrist_extent=extent+.045*scale
    with torch.no_grad(): original=body(**params)@R.T*scale+C
    feet=original[:,[7,8,10,11]]
    speed=torch.linalg.vector_norm(torch.diff(feet,dim=0,prepend=feet[:1]),dim=-1)*float(old['fps'])
    floor_weight=torch.exp(-(speed/.15)**2)*torch.exp(-((feet[:,:,2]-feet[:,:,2].quantile(.1,dim=0))/.08)**2)
    table=scene['table']; yaw=table['yaw_radians']
    T=tensor(Rotation.from_euler('z',yaw).as_matrix())
    center=tensor([*table['center_xy'],table['height']-.012]); size=tensor([table['length']/2,table['width']/2,.012])
    K=tensor(old['K_fullimg']); detected=tensor(detector); dw=detected[:,:,2].clamp(0,1)**2
    optimizer=torch.optim.Adam([v for v in params.values() if v.requires_grad],lr=.003)
    history=[]
    for iteration in range(240):
        optimizer.zero_grad(); camera=body(**params); world=camera@R.T*scale+C
        hands=world[:,[20,21]]; delta=hands-obj[:,None]
        # Closest point on an upright object's bounding surface, re-evaluated
        # every iteration. No hand is pinned during an assigned time interval.
        with torch.no_grad():
            nearest=delta.clamp(-wrist_extent,wrist_extent)
            inside=(delta.abs()<wrist_extent).all(-1)
            axis=(wrist_extent-delta.abs()).argmin(-1)
            for a in range(3):
                mask=inside&(axis==a)
                nearest[:,:,a]=torch.where(mask,torch.where(delta[:,:,a]>=0,wrist_extent[a],-wrist_extent[a]),nearest[:,:,a])
            target=obj[:,None]+nearest
        touch=(((hands-target)**2).sum(-1)*hw).sum()/hw.sum().clamp(min=1)
        pixel=coco(**params)@K.transpose(1,2)
        pixel=pixel[:,:,:2]/pixel[:,:,2:].clamp(min=.1)
        reprojection=(((pixel-detected[:,:,:2])/100).square().sum(-1)*dw).sum()/dw.sum().clamp(min=1)
        support=(((world[:,[7,8,10,11]]-feet)**2).sum(-1)*floor_weight).mean()
        collision=world.new_tensor(0.)
        for _,a,b,radius in PARTS:
            points=world[:,a,None]*(1-torch.linspace(0,1,7)[None,:,None])+world[:,b,None]*torch.linspace(0,1,7)[None,:,None]
            local=(points-center)@T; q=local.abs()-size
            sdf=q.clamp(min=0).norm(dim=-1)+q.max(-1).values.clamp(max=0)
            collision+=torch.relu(radius*scale-sdf).square().mean()
            collision+=torch.relu(radius*scale-points[:,:,2]).square().mean()
            q=(points-obj[:,None]).abs()-extent
            object_sdf=q.clamp(min=0).norm(dim=-1)+q.max(-1).values.clamp(max=0)
            collision+=torch.relu(radius*scale-object_sdf).square().mean()
        self_collision=world.new_tensor(0.)
        for i,(_,a,b,ra) in enumerate(PARTS):
            for j,(_,c,d,rb) in enumerate(PARTS[i+1:],i+1):
                if (i,j) in ADJACENT or (i,j)==(6,9):continue
                # Closest points of capsule segments; alternating clamped
                # projections handle zero-length head and parallel segments.
                u=world[:,b]-world[:,a];v=world[:,d]-world[:,c]
                aa=(u*u).sum(-1).clamp(min=1e-8);bb=(v*v).sum(-1).clamp(min=1e-8)
                t=world.new_zeros(len(world))
                for _ in range(4):
                    s=(((world[:,c]+t[:,None]*v-world[:,a])*u).sum(-1)/aa).clamp(0,1)
                    t=(((world[:,a]+s[:,None]*u-world[:,c])*v).sum(-1)/bb).clamp(0,1)
                separation=(world[:,a]+s[:,None]*u-world[:,c]-t[:,None]*v).norm(dim=-1)
                self_collision+=torch.relu((ra+rb)*scale+.002-separation).square().mean()
        pose_prior=sum((params[k]-prior[k]).square().mean() for k in ['body_pose','global_orient','transl'])
        smooth=((world[2:]-2*world[1:-1]+world[:-2])-(original[2:]-2*original[1:-1]+original[:-2])).square().mean()
        world_prior=(world-original).square().mean()
        loss=reprojection+80*touch+30*support+2000*collision+2000*self_collision+.05*pose_prior+5*world_prior+20*smooth
        loss.backward()
        if not torch.isfinite(loss) or any(v.grad is not None and not torch.isfinite(v.grad).all() for v in params.values()):
            raise RuntimeError('Nonfinite human fit; candidate not exported')
        torch.nn.utils.clip_grad_norm_([v for v in params.values() if v.requires_grad],5.)
        optimizer.step()
        if iteration%40==0:
            record=dict(iteration=iteration,loss=float(loss),contact_m=float(touch.sqrt()),collision_proxy_loss=float(collision),reprojection_normalized=float(reprojection))
            history.append(record);print('HUMAN',record,flush=True)
    with torch.no_grad(): incam=body(**params).numpy(); skeleton=body.get_skeleton(params['betas'])[:,0].numpy()
    c=old['incam_joints_smpl24'][0]; w=old['global_joints_smpl24'][0]
    u,_,vt=np.linalg.svd((c-c.mean(0)).T@(w-w.mean(0))); rcw=vt.T@u.T
    if np.linalg.det(rcw)<0: vt[-1]*=-1;rcw=vt.T@u.T
    tcw=w.mean(0)-rcw@c.mean(0)
    export=dict(fps=old['fps'],K_fullimg=old['K_fullimg'],incam_joints_smpl24=incam)
    for k,v in params.items():export['incam_'+k]=v.detach().numpy()
    export['global_body_pose']=export['incam_body_pose'].copy();export['global_betas']=export['incam_betas'].copy()
    export['global_global_orient']=Rotation.from_matrix(rcw@Rotation.from_rotvec(export['incam_global_orient']).as_matrix()).as_rotvec().astype(np.float32)
    export['global_transl']=((export['incam_transl']+skeleton)@rcw.T+tcw-skeleton).astype(np.float32)
    with torch.no_grad():export['global_joints_smpl24']=body(**{k:tensor(export['global_'+k]) for k in params}).numpy()
    assert all(np.isfinite(v).all() for v in export.values())
    np.savez(folder/'human_parameters.npz',**export)
    world=incam@np.asarray(meta['camera_to_robotworld_rotation']).T*scale+np.asarray(meta['camera_position'])
    return world, history


def fit_robot(folder, world, objects, hand_weights):
    old=dict(np.load(folder/'g1_motion.npz')); model=collision_model(folder); data=mujoco.MjData(model)
    ids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,name) for _,name,_ in MAP]
    indices=[i for i,_,_ in MAP]; weights=np.sqrt([w for _,_,w in MAP])
    jac=np.zeros((3,model.nv)); allq=[]; bodies=[]; errors=[]; penetrations=[]
    for frame, initial in enumerate(old['qpos']):
        weights[-2:]=np.sqrt(3+30*hand_weights[frame])
        data.qpos[:]=initial; data.mocap_pos[0]=objects[frame]
        target=world[frame,indices].copy(); target[3:5,2]=np.maximum(target[3:5,2],.065)
        previous=allq[-1] if allq else initial
        for iteration in range(80):
            mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
            rows=[]; rhs=[]
            for j,bi in enumerate(ids):
                mujoco.mj_jacBody(model,data,jac,None,bi)
                rows.extend(jac*weights[j]);rhs.extend((target[j]-data.xpos[bi])*weights[j])
            for contact in contacts(model,data):
                a=np.zeros_like(jac);b=np.zeros_like(jac)
                mujoco.mj_jac(model,data,a,None,contact.pos,int(model.geom_bodyid[contact.geom1]))
                mujoco.mj_jac(model,data,b,None,contact.pos,int(model.geom_bodyid[contact.geom2]))
                row=contact.frame[:3]@(b-a)
                if np.linalg.norm(row)>1e-9:rows.append(row*20);rhs.append((.0005-contact.dist)*20)
            J=np.asarray(rows);r=np.asarray(rhs);prior=np.zeros(model.nv)
            mujoco.mj_differentiatePos(model,prior,1.,data.qpos,previous)
            delta=np.linalg.solve(J.T@J+np.eye(model.nv)*.025,J.T@r+.02*prior)
            delta*=min(1.,.06/max(np.max(np.abs(delta)),1e-9))
            mujoco.mj_integratePos(model,data.qpos,delta,1.)
            for joint in range(1,model.njnt):
                if model.jnt_limited[joint]:
                    qi=model.jnt_qposadr[joint];data.qpos[qi]=np.clip(data.qpos[qi],*model.jnt_range[joint])
            if np.linalg.norm(delta)<1e-5:break
        # Final inequality projection: do not let a pose-fitting benefit pay for
        # penetration. The tracked object stays fixed during robot correction.
        for _ in range(160):
            rows=[];rhs=[]
            for contact in contacts(model,data):
                a=np.zeros_like(jac);b=np.zeros_like(jac)
                mujoco.mj_jac(model,data,a,None,contact.pos,int(model.geom_bodyid[contact.geom1]))
                mujoco.mj_jac(model,data,b,None,contact.pos,int(model.geom_bodyid[contact.geom2]))
                row=contact.frame[:3]@(b-a)
                if np.linalg.norm(row)>1e-9:rows.append(row);rhs.append(.0005-contact.dist)
            if not rows:break
            J=np.asarray(rows);r=np.asarray(rhs)
            delta=np.linalg.solve(J.T@J+np.eye(model.nv)*.002,J.T@r)
            delta*=min(.8,.03/max(np.max(np.abs(delta)),1e-9))
            mujoco.mj_integratePos(model,data.qpos,delta,1.)
            for joint in range(1,model.njnt):
                if model.jnt_limited[joint]:
                    qi=model.jnt_qposadr[joint];data.qpos[qi]=np.clip(data.qpos[qi],*model.jnt_range[joint])
        found=contacts(model,data);allq.append(data.qpos.copy());bodies.append(data.xpos.copy())
        errors.append(np.linalg.norm(target-data.xpos[ids],axis=1));penetrations.append(max([-c.dist for c in found],default=0.))
        if frame%60==0:print('G1',frame,'fit_cm',float(np.mean(errors[-1])*100),'penetration_mm',penetrations[-1]*1000,flush=True)
    q=np.asarray(allq);assert np.isfinite(q).all()
    old.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:],body_positions=np.asarray(bodies),target_joints_zup=world,fit_errors_m=np.asarray(errors))
    # Earlier orientation/contact diagnostics do not describe this fit.
    for key in ['orientation_errors_radians','foot_contact']:old.pop(key,None)
    np.savez(folder/'g1_motion.npz',**old)
    return dict(mean_fit_cm=float(np.mean(errors)*100),max_penetration_m=float(max(penetrations)),frames_with_penetration=int(np.count_nonzero(penetrations)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--clip',type=int,required=True);args=parser.parse_args()
    os.chdir(ROOT/'GVHMR');sys.path.insert(0,str(ROOT/'GVHMR'))
    import torch
    torch.set_num_threads(2);torch.manual_seed(42)
    folder=prepare(args.clip);started=time.time()
    dump(folder/'contact_fit_state.json',dict(complete=False,pid=os.getpid(),stage='evidence',started=started))
    try:
        meta,scene,objects,half,weights,detector,track=evidence(args.clip,folder,torch)
        dump(folder/'contact_fit_state.json',dict(complete=False,pid=os.getpid(),stage='human',started=started))
        world,history=fit_human(folder,meta,scene,objects,half,weights,detector,torch)
        old=dict(np.load(folder/'object_motion.npz'));old['position']=objects
        np.savez(folder/'object_motion.npz',**old)
        dump(folder/'contact_fit_state.json',dict(complete=False,pid=os.getpid(),stage='robot',started=started))
        robot=fit_robot(folder,world,objects,weights)
        scene['contacts']={'method':'continuous evidence weights; no grasp/release frame assignments','evidence':'interaction_evidence.npz'}
        scene['object']['trajectory_method']='source image track and initial support anchored size-depth estimate'
        dump(folder/'scene_parameters.json',scene)
        meta['method']='v9 continuous contact-aware human targets and collision-penalized G1 IK'
        meta['mean_fit_cm']=robot['mean_fit_cm']
        for key in ['p95_fit_cm','per_target_mean_cm','orientation_mean_error_degrees']:meta.pop(key,None)
        meta['limitations']=['Kinematic candidate; review contact_fit.json and fresh collision audit','No dynamic feasibility claim']
        dump(folder/'retarget_receipt.json',meta)
        report=dict(complete=True,clip=args.clip,frames=len(world),phase_labels=False,source_revision='v8',
                    source_track_join_disagreement_px=track['join_disagreement_px'],human_history=history,robot=robot,
                    method='Continuous image-proximity contact weights, pose reprojection, soft foot support, geometric clearance and temporal priors',
                    limitations=['Object depth inferred from image size and initial support; occlusion remains uncertain','Upright object orientation retained','Human fitting uses sampled capsule clearance against floor/table; full-scene audit required','Kinematic fitting is not dynamic feasibility or task-success validation'],review_required=True)
        dump(folder/'contact_fit.json',report)
        dump(folder/'contact_fit_state.json',dict(complete=True,pid=os.getpid(),finished=time.time()))
        print('CONTACT_FIT_COMPLETE',args.clip,robot,flush=True)
    except Exception as exc:
        dump(folder/'contact_fit_state.json',dict(complete=False,pid=os.getpid(),error=str(exc),finished=time.time()))
        raise


if __name__=='__main__':main()
