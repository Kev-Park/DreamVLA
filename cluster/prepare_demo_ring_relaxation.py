"""Small, explicitly scoped left-ring articulation candidates for clip03.

No fitting loss is changed. The right-hand pose, body, camera, object and robot
qpos are preserved. All new geometry, contact and temporal checks are required.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from demo_human_surface import load_surface

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
p.add_argument('--degrees',type=int,nargs='+',default=[2,5,10])
a=p.parse_args();src=a.source.resolve();out=a.destination.resolve()
if len(set(a.degrees))!=len(a.degrees) or any(not 0<d<=60 for d in a.degrees):
    raise ValueError('Specify unique relaxation angles in (0,60] degrees')
h=dict(np.load(src/'human_parameters.npz'));count=len(h['incam_body_pose'])
if count<=224:raise ValueError('This candidate targets the diagnosed clip03 interval')
frames=np.arange(208,225);gain=np.minimum(np.clip((frames-208)/7,0,1),np.clip((224-frames)/7,0,1))
gain=gain*gain*(3-2*gain);critical=np.array([215,216,217]);channels=slice(36,39)
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite,SmplxLiteSmplN24
surface=load_surface(SmplxLite().eval(),src);joints=SmplxLiteSmplN24().eval()
labels=surface.lbs_weights.argmax(1).numpy();right=(labels==21)|(labels>=40)
def vertices(data):
    surface.other_default_pose=torch.tensor(data['incam_other_pose'][critical])
    with torch.no_grad():return surface(**{k:torch.tensor(data['incam_'+k][critical]) for k in ['body_pose','betas','global_orient','transl']}).numpy()
baseline=vertices(h);meta=json.loads((src/'retarget_receipt.json').read_text());out.mkdir(parents=True,exist_ok=False)
summary=[]
for degrees in a.degrees:
    candidate={k:v.copy() for k,v in h.items()};changed=[]
    for coord in ['incam','global']:
        key=coord+'_other_pose';pose=h[key][frames,channels];angle=np.linalg.norm(pose,axis=1)
        reduction=np.minimum(np.radians(degrees)*gain,angle)
        candidate[key][frames,channels]=pose*(1-reduction/np.maximum(angle,1e-12))[:,None]
        changed.append(float(np.degrees(reduction).max()))
        for start in range(0,len(frames),4):
            selected=frames[start:start+4];joints.other_default_pose=torch.tensor(candidate[key][selected])
            with torch.no_grad():v=joints(**{k:torch.tensor(candidate[coord+'_'+k][selected],dtype=torch.float32) for k in ['body_pose','betas','global_orient','transl']}).numpy()
            candidate[coord+'_joints_smpl24'][selected]=v
        keep=np.ones(99,dtype=bool);keep[channels]=False
        assert np.array_equal(candidate[key][:,keep],h[key][:,keep])
        assert np.array_equal(candidate[coord+'_body_pose'],h[coord+'_body_pose'])
    delta=vertices(candidate)-baseline
    dst=out/f'relax{degrees:02d}'/'clip03';dst.mkdir(parents=True)
    for name in ['scene.xml','scene_parameters.json','object_motion.npz','retarget_receipt.json','human_surface_model.npz','human_surface_settings.json','hand_model.json','environment']:
        if (src/name).exists():(dst/name).symlink_to((src/name).resolve(),target_is_directory=(src/name).is_dir())
    np.savez(dst/'human_parameters.npz',**candidate)
    motion=dict(np.load(src/'g1_motion.npz'))
    motion['target_joints_zup']=candidate['incam_joints_smpl24']@np.array(meta['camera_to_robotworld_rotation']).T*meta['human_to_robot_scale']+meta['camera_position']
    np.savez(dst/'g1_motion.npz',**motion)
    receipt=dict(candidate_only=True,source=str(src),smplx_joint=34,joint_name='left_ring1',other_pose_channels=[36,37,38],
        affected_window=[208,224],full_amplitude_frames=[215,217],maximum_rotation_change_degrees=max(changed),
        right_hand_pose_parameters_unchanged=True,body_pose_parameters_unchanged=True,robot_qpos_unchanged=True,
        right_surface_max_change_m=float(np.linalg.norm(delta[:,right],axis=-1).max()),
        entire_surface_max_change_m=float(np.linalg.norm(delta,axis=-1).max()),
        surface_offset_cache_not_revalidated=True,contact_and_temporal_validation_complete=False,
        input_sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in [src/'human_parameters.npz',src/'g1_motion.npz',src/'human_surface_model.npz',src/'human_surface_settings.json',Path(__file__)]})
    (dst/'ring_relaxation_receipt.json').write_text(json.dumps(receipt,indent=2));summary.append(receipt)
    print('RING_CANDIDATE',degrees,receipt['right_surface_max_change_m'],receipt['entire_surface_max_change_m'],flush=True)
(out/'ring_candidates.json').write_text(json.dumps(summary,indent=2))
