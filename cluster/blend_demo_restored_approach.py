"""Blend into an observed-articulation approach without changing earlier poses.

This isolated candidate uses the existing 12-frame transition duration. It
changes no fitting loss, root placement, object motion, timing or robot qpos.
All changed human poses require fresh image, collision and temporal audits.
"""
import argparse,hashlib,json,os,sys
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation

p=argparse.ArgumentParser(description=__doc__)
for name in ['original','restored','destination']:p.add_argument(name,type=Path)
a=p.parse_args();src=a.original.resolve();restored=a.restored.resolve();dst=a.destination.resolve()
receipt=json.loads((restored/'contact_transition.json').read_text())
end,contact=receipt['transition_frames'];start=end-(contact-end)
if not 0<=start<end<contact:raise ValueError('Invalid existing transition window')
old=dict(np.load(src/'human_parameters.npz'));target=dict(np.load(restored/'human_parameters.npz'))
# Preserve the leg stance, whose restoration caused floor penetrations. The
# spine/neck are included because retaining their old repaired poses leaves
# a measured 32.7-degree neck jump and displaces the restored arm chain.
upper_body_joints=[3,6,9,12,13,14,15,16,17,18,19,20,21]
preserved=[j-1 for j in range(1,22) if j not in upper_body_joints]
for coordinate in ['incam','global']:
    k=coordinate+'_body_pose';shape=target[k].shape
    value=target[k].reshape(len(target[k]),21,3).copy()
    value[:,preserved]=old[k].reshape(len(old[k]),21,3)[:,preserved]
    target[k]=value.reshape(shape)
h={k:v.copy() for k,v in old.items()}
for k in ['K_fullimg','incam_transl','incam_global_orient','incam_betas','global_transl','global_global_orient','global_betas']:
    if not np.array_equal(old[k],target[k]):raise ValueError('Changed non-articulation input: '+k)
frames=np.arange(start+1,end);t=(frames-start)/(end-start);gain=t*t*(3-2*t)
for coordinate in ['incam','global']:
    for field in ['body_pose','other_pose']:
        k=coordinate+'_'+field
        if not np.array_equal(old[k][contact:],target[k][contact:]):raise ValueError('Contact poses differ')
        shape=old[k][frames].shape
        after=Rotation.from_rotvec(target[k][frames].reshape(-1,3))
        # Decay the fixed start-frame offset onto the observed trajectory.
        # Mixing each old frame would carry old repair discontinuities into
        # the blend, even though its end-to-end interpolation is smooth.
        initial=Rotation.from_rotvec(old[k][start].reshape(-1,3))*Rotation.from_rotvec(target[k][start].reshape(-1,3)).inv()
        delta=initial.as_rotvec()[None]*(1-gain[:,None,None])
        blended=Rotation.from_rotvec(delta.reshape(-1,3))*after
        h[k][frames]=blended.as_rotvec().reshape(shape)
        h[k][end:]=target[k][end:]
        if field=='body_pose':
            h[k].reshape(len(h[k]),21,3)[:,preserved]=old[k].reshape(len(old[k]),21,3)[:,preserved]
            assert np.array_equal(h[k].reshape(len(h[k]),21,3)[:,preserved],old[k].reshape(len(old[k]),21,3)[:,preserved])
        assert np.array_equal(h[k][:start+1],old[k][:start+1])
dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','object_motion.npz',
             'hand_model.json','manual_path_edits.json','human_surface_settings.json',
             'human_surface_model.npz','environment']:
    if (src/name).exists():(dst/name).symlink_to((src/name).resolve(),target_is_directory=(src/name).is_dir())
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLiteSmplN24
model=SmplxLiteSmplN24().float().eval()
for coordinate in ['incam','global']:
    parts=[]
    for i in range(0,len(h[coordinate+'_body_pose']),8):
        model.other_default_pose=torch.tensor(h[coordinate+'_other_pose'][i:i+8],dtype=torch.float32)
        with torch.no_grad():parts.append(model(**{k:torch.tensor(h[coordinate+'_'+k][i:i+8],dtype=torch.float32) for k in ['body_pose','betas','global_orient','transl']}).numpy())
    h[coordinate+'_joints_smpl24']=np.concatenate(parts)
np.savez(dst/'human_parameters.npz',**h)
meta=json.loads((src/'retarget_receipt.json').read_text());motion=dict(np.load(src/'g1_motion.npz'))
motion['target_joints_zup']=h['incam_joints_smpl24']@np.array(meta['camera_to_robotworld_rotation']).T*meta['human_to_robot_scale']+meta['camera_position']
np.savez(dst/'g1_motion.npz',**motion)
angles={}
for label,data in [('original',old),('candidate',h)]:
    poses=data['incam_body_pose'][start:contact+1].reshape(contact-start+1,-1,3)
    m=Rotation.from_rotvec(poses.reshape(-1,3)).as_matrix().reshape(*poses.shape[:2],3,3)
    angles[label]=float(np.degrees(np.linalg.norm(Rotation.from_matrix((m[1:]@m[:-1].swapaxes(-1,-2)).reshape(-1,3,3)).as_rotvec(),axis=-1)).max())
(dst/'approach_blend_receipt.json').write_text(json.dumps(dict(candidate_only=True,
    source=str(src),restored=str(restored),blend_frames=[start,end],contact_start=contact,
    unchanged_prefix_end=start,contact_poses_unchanged=True,robot_qpos_unchanged=True,
    restored_body_joints=upper_body_joints,leg_pose_parameters_preserved=True,
    maximum_body_joint_step_degrees=angles,source_sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in [src/'human_parameters.npz',restored/'human_parameters.npz']},
    image_self_scene_temporal_audits_required=True),indent=2))
print('RESTORED_APPROACH_BLEND',json.dumps(angles),flush=True)
