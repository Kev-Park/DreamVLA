"""Joint-space G1 reconstruction from recovered SMPL joints.

Produces articulated qpos, editable primitive scene parameters, and numeric fit
diagnostics. This is kinematic retargeting, not a validated control policy.
"""
import argparse
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path.home()/'kevin'
MODEL = ROOT/'holosoma/src/holosoma_retargeting/holosoma_retargeting/models/g1/g1_29dof.xml'
MAP = [(0,'pelvis',1.),(4,'left_knee_link',1.),(5,'right_knee_link',1.),
       (7,'left_ankle_roll_link',3.),(8,'right_ankle_roll_link',3.),
       (16,'left_shoulder_pitch_link',.8),(17,'right_shoulder_pitch_link',.8),
       (18,'left_elbow_link',1.5),(19,'right_elbow_link',1.5),
       (20,'left_wrist_yaw_link',3.),(21,'right_wrist_yaw_link',3.)]


def robot_xml():
    tree = ET.parse(MODEL)
    tree.getroot().find('compiler').set('meshdir',str(MODEL.parent/'assets'))
    return tree


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clip',type=int,required=True)
    parser.add_argument('--output-root',type=Path,default=ROOT/'eval_videos/demo_reconstruction_v2')
    args = parser.parse_args()
    folder = args.output_root/f'clip{args.clip:02d}'
    source = np.load(folder/'human_parameters.npz')
    joints = source['global_joints_smpl24'].copy()
    # Right-handed conversion from GVHMR Y-up to Z-up.
    convert = np.array([[1,0,0],[0,0,-1],[0,1,0.]])
    joints = joints @ convert.T
    ground = np.percentile(joints[:,[10,11],2],5)
    joints[:,:,2] -= ground
    human_height = float(np.median(joints[:15,15,2])+.13)
    scale = 1.32/human_height
    joints *= scale
    origin = joints[0,0].copy(); origin[2] = 0
    joints -= origin
    tree = robot_xml()
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding='unicode'))
    data = mujoco.MjData(model)
    ids = [mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,n) for _,n,_ in MAP]
    assert min(ids)>=0 and model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    indices = [i for i,_,_ in MAP]
    weights = np.repeat(np.sqrt([w for _,_,w in MAP]),3)
    allq=[]; errors=[]; bodypos=[]
    data.qpos[:]=model.qpos0
    left = joints[0,1]-joints[0,2]; left[2]=0; left/=np.linalg.norm(left)
    forward=np.cross(left,[0,0,1.])
    rotation=Rotation.from_matrix(np.stack([forward,left,[0,0,1.]],axis=1))
    data.qpos[3:7]=rotation.as_quat()[[3,0,1,2]]
    data.qpos[:3]=joints[0,0]
    previous=data.qpos.copy()
    jac=np.zeros((3,model.nv)); regular=np.eye(model.nv)*.018
    regular[:6,:6]*=.3
    jacrot=np.zeros((3,model.nv))
    def basis(left, up):
        up=up/np.linalg.norm(up)
        left=left-up*np.dot(left,up); left/=np.linalg.norm(left)
        return np.stack([np.cross(left,up),left,up],axis=1)
    orient_ids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,n) for n in
                ['pelvis','torso_link','left_ankle_roll_link','right_ankle_roll_link']]
    assert min(orient_ids)>=0
    feet=joints[:,[7,8]].copy()
    velocity=np.linalg.norm(np.diff(feet,axis=0,prepend=feet[:1]),axis=-1)*float(source['fps'])
    contact=(velocity<.12)&(feet[:,:,2]<np.percentile(feet[:,:,2],20,axis=0)+.04)
    # Anchor each contiguous low-speed floor-contact interval to its median position.
    for foot in range(2):
        start=0
        while start<len(feet):
            if not contact[start,foot]: start+=1; continue
            end=start+1
            while end<len(feet) and contact[end,foot]: end+=1
            if end-start>=4:
                feet[start:end,foot,:2]=np.median(feet[start:end,foot,:2],axis=0)
            start=end
    orientation_errors=[]
    for frame,targetall in enumerate(joints):
        target=targetall[indices].copy()
        target[3:5]=feet[frame]
        rotations=[basis(targetall[1]-targetall[2],targetall[3]-targetall[0]),
                   basis(targetall[16]-targetall[17],targetall[12]-targetall[9])]
        for ankle,toe in [(7,10),(8,11)]:
            forward=targetall[toe]-targetall[ankle]; forward[2]=0
            forward/=np.linalg.norm(forward)
            rotations.append(np.stack([forward,np.cross([0,0,1.],forward),[0,0,1.]],axis=1))
        # Ankle origins are above the physical soles.
        target[3:5,2]=np.maximum(target[3:5,2],.065)
        if frame:
            data.qpos[:3]+=joints[frame,0]-joints[frame-1,0]
        for _ in range(45):
            mujoco.mj_forward(model,data)
            residual=(target-data.xpos[ids]).reshape(-1)*weights
            matrices=[]
            for bi in ids:
                mujoco.mj_jacBody(model,data,jac,None,bi)
                matrices.append(jac.copy())
            j=np.concatenate(matrices)*weights[:,None]
            for bi,desired,weight in zip(orient_ids,rotations,[.35,.4,.3,.3]):
                current=data.xmat[bi].reshape(3,3)
                angular=Rotation.from_matrix(desired@current.T).as_rotvec()
                mujoco.mj_jacBody(model,data,None,jacrot,bi)
                residual=np.concatenate([residual,angular*weight])
                j=np.concatenate([j,jacrot*weight])
            prior=np.zeros(model.nv)
            mujoco.mj_differentiatePos(model,prior,1.,data.qpos,previous)
            delta=np.linalg.solve(j.T@j+regular+np.eye(model.nv)*.003,
                                  j.T@residual+regular@prior)
            delta=np.clip(delta,-.12,.12)
            mujoco.mj_integratePos(model,data.qpos,delta,1.)
            for ji in range(1,model.njnt):
                if model.jnt_limited[ji]:
                    qi=model.jnt_qposadr[ji]
                    data.qpos[qi]=np.clip(data.qpos[qi],*model.jnt_range[ji])
            if np.linalg.norm(delta)<1e-5: break
        mujoco.mj_forward(model,data)
        allq.append(data.qpos.copy()); bodypos.append(data.xpos.copy())
        errors.append(np.linalg.norm(target-data.xpos[ids],axis=1))
        orientation_errors.append([np.linalg.norm(Rotation.from_matrix(r@data.xmat[bi].reshape(3,3).T).as_rotvec()) for bi,r in zip(orient_ids,rotations)])
        previous=data.qpos.copy()
        if frame%60==0: print('frame',frame,'mean_fit_cm',float(np.mean(errors[-1])*100),flush=True)
    qpos=np.asarray(allq); errors=np.asarray(errors); bodypos=np.asarray(bodypos)
    assert np.isfinite(qpos).all()
    names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,i) for i in range(1,model.njnt)]
    np.savez(folder/'g1_motion.npz',fps=source['fps'],time=np.arange(len(qpos))/30,
             qpos=qpos,root_translation=qpos[:,:3],root_quaternion_wxyz=qpos[:,3:7],
             joint_positions=qpos[:,7:],joint_names=np.array(names),
             foot_contact=contact,orientation_errors_radians=np.asarray(orientation_errors),
             target_joints_zup=joints,fit_errors_m=errors,body_positions=bodypos,
             body_names=np.array([mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,i) or 'world' for i in range(model.nbody)]))
    # Source camera -> recovered world -> scaled robot-world transforms.
    # Use all body joints in the first frame to estimate rigid camera alignment.
    camera=source['incam_joints_smpl24'][0]; world=source['global_joints_smpl24'][0]
    ac=camera-camera.mean(0); bc=world-world.mean(0)
    u,_,vt=np.linalg.svd(ac.T@bc); rcw=vt.T@u.T
    if np.linalg.det(rcw)<0:
        vt[-1]*=-1; rcw=vt.T@u.T
    tcw=world.mean(0)-rcw@camera.mean(0)
    camera_rotation=convert@rcw
    camera_position=(convert@tcw-np.array([0,0,ground]))*scale-origin
    metadata=dict(complete=True,frames=len(qpos),joint_count=len(names),fps=30,
        model=str(MODEL),method='position and pelvis/torso/foot orientation IK; contact interval anchors; temporal prior and joint limits',
        orientation_mean_error_degrees=np.degrees(np.mean(orientation_errors,axis=0)).tolist(),
        human_height_estimate_m=human_height,human_to_robot_scale=scale,
        root_quaternion_order='wxyz',axes='Z-up, metres',
        camera_to_robotworld_rotation=camera_rotation.tolist(),camera_position=camera_position.tolist(),
        camera_intrinsics=source['K_fullimg'][0].tolist(),
        mean_fit_cm=float(errors.mean()*100),p95_fit_cm=float(np.percentile(errors,95)*100),
        per_target_mean_cm={name:float(errors[:,i].mean()*100) for i,(_,name,_) in enumerate(MAP)},
        limitations=['kinematic reference, not dynamically validated', 'no recovered finger articulation',
                    'metric scale inferred from human model', 'scene collision constraints not yet applied'])
    (folder/'retarget_receipt.json').write_text(json.dumps(metadata,indent=2))
    tree.write(folder/'g1_articulated.xml',encoding='unicode')
    print('RETARGET_COMPLETE',args.clip,metadata['mean_fit_cm'],flush=True)


if __name__=='__main__':
    main()
