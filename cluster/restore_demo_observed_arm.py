"""Restore observed left-arm articulation through an edited discontinuity.

Direct pose candidate only: no fitting objective, timing, root, right arm,
finger articulation, object path or robot qpos changes. Independent audits are
required before use. The source-video pose estimate remains an imperfect prior.
"""
import argparse, hashlib, json, os, sys
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation

p=argparse.ArgumentParser(description=__doc__)
for key in ['source','observed','destination']:p.add_argument(key,type=Path)
p.add_argument('--window',nargs=2,type=int,required=True)
p.add_argument('--plateau',nargs=2,type=int,required=True)
a=p.parse_args();src=a.source.resolve();obs=a.observed.resolve();dst=a.destination.resolve()
h=dict(np.load(src/'human_parameters.npz'));o=dict(np.load(obs/'human_parameters.npz'))
n=len(h['incam_body_pose']);lo,hi=a.window;first,last=a.plateau
if not 0<=lo<first<=last<hi<n or len(o['incam_body_pose'])!=n:raise ValueError('Invalid aligned interval')
frames=np.arange(lo,hi+1);gain=np.minimum(np.clip((frames-lo)/(first-lo),0,1),np.clip((hi-frames)/(hi-last),0,1));gain=gain*gain*(3-2*gain)
joints=np.array([13,16,18,20])-1
data={k:v.copy() for k,v in h.items()}
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLiteSmplN24
model=SmplxLiteSmplN24().float().eval();parents=model.parents.tolist()[:22]
orientation_errors={}
for coord in ['incam','global']:
    key=coord+'_body_pose';before=h[key].reshape(n,21,3);observed=o[key].reshape(n,21,3);value=data[key].reshape(n,21,3)
    # Joint angles are relative to their parents. Restore observed absolute
    # orientations after accounting for the already-edited parent chain.
    obs_local=Rotation.from_rotvec(observed[frames].reshape(-1,3)).as_matrix().reshape(len(frames),21,3,3)
    current_local=Rotation.from_rotvec(before[frames].reshape(-1,3)).as_matrix().reshape(len(frames),21,3,3)
    obs_world=[Rotation.from_rotvec(o[coord+'_global_orient'][frames].reshape(-1,3)).as_matrix()]
    new_world=[Rotation.from_rotvec(h[coord+'_global_orient'][frames].reshape(-1,3)).as_matrix()]
    errors=[]
    for joint in range(1,22):
        parent=int(parents[joint]);obs_world.append(obs_world[parent]@obs_local[:,joint-1])
        local=current_local[:,joint-1]
        if joint-1 in joints:
            target=new_world[parent].swapaxes(-1,-2)@obs_world[joint]
            old=Rotation.from_matrix(local);desired=Rotation.from_matrix(target)
            delta=(desired*old.inv()).as_rotvec()*gain[:,None]
            blend=Rotation.from_rotvec(delta)*old
            value[frames,joint-1]=blend.as_rotvec()
            local=blend.as_matrix()
        new_world.append(new_world[parent]@local)
        if joint-1 in joints:
            select=(frames>=first)&(frames<=last)
            errors.append(float(Rotation.from_matrix((new_world[joint]@obs_world[joint].swapaxes(-1,-2))[select]).magnitude().max()))
    orientation_errors[coord]=max(errors)
    if orientation_errors[coord]>1e-6:raise ValueError('Observed world orientation was not restored')
    value[[lo,hi]]=before[[lo,hi]]
    assert np.array_equal(value[:,np.setdiff1d(np.arange(21),joints)],before[:,np.setdiff1d(np.arange(21),joints)])
for coord in ['incam','global']:
    for start in range(0,len(frames),4):
        ids=frames[start:start+4];model.other_default_pose=torch.tensor(data[coord+'_other_pose'][ids],dtype=torch.float32)
        with torch.no_grad():v=model(**{k:torch.tensor(data[coord+'_'+k][ids],dtype=torch.float32) for k in ['body_pose','betas','global_orient','transl']}).numpy()
        data[coord+'_joints_smpl24'][ids]=v
dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','object_motion.npz','retarget_receipt.json','human_surface_model.npz','human_surface_settings.json','hand_model.json','environment']:
    if (src/name).exists():(dst/name).symlink_to((src/name).resolve(),target_is_directory=(src/name).is_dir())
np.savez(dst/'human_parameters.npz',**data)
meta=json.loads((src/'retarget_receipt.json').read_text());motion=dict(np.load(src/'g1_motion.npz'))
motion['target_joints_zup']=data['incam_joints_smpl24']@np.array(meta['camera_to_robotworld_rotation']).T*meta['human_to_robot_scale']+meta['camera_position']
np.savez(dst/'g1_motion.npz',**motion)
steps={}
for label,d in [('source',h),('candidate',data),('observed',o)]:
    v=d['incam_body_pose'].reshape(n,21,3)[lo:hi+1,joints]
    r=Rotation.from_rotvec(v.reshape(-1,3)).as_matrix().reshape(len(v),len(joints),3,3)
    angles=Rotation.from_matrix((r[1:]@r[:-1].swapaxes(-1,-2)).reshape(-1,3,3)).magnitude().reshape(len(v)-1,len(joints))*180/np.pi
    steps[label]=dict(maximum_degrees=float(angles.max()),frame=int(lo+1+np.unravel_index(angles.argmax(),angles.shape)[0]),joint=int(joints[np.unravel_index(angles.argmax(),angles.shape)[1]]+1))
receipt=dict(candidate_only=True,source=str(src),observed=str(obs),window=a.window,plateau=a.plateau,modified_joints=(joints+1).tolist(),maximum_joint_steps=steps,
    restoration='Observed scene-coordinate orientations converted through current parent chain',plateau_orientation_error_radians=orientation_errors,
    roots_timing_fingers_right_arm_object_and_robot_qpos_unchanged=True,all_image_collision_contact_audits_pending=True,
    input_sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in [src/'human_parameters.npz',obs/'human_parameters.npz']})
(dst/'observed_arm_restoration.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
