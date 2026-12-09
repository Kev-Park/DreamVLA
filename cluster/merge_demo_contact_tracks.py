"""Merge closed right-arm tracks while preserving independent left-arm repairs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import numpy as np
import torch

p=argparse.ArgumentParser(description=__doc__)
for name in ['source','sequence','forward','backward','destination']:p.add_argument(name,type=Path)
a=p.parse_args();src=a.source.resolve();dst=a.destination.resolve()
forward=a.forward.resolve();backward=a.backward.resolve()
h=dict(np.load(src/'human_parameters.npz'));original={k:v.copy() for k,v in h.items()}
arms=np.array([3*(j-1)+k for j in [14,17,19,21] for k in range(3)])
fingers=np.arange(54,99);receipts=[];merged_rows=[]
for donor,first,last in [(backward,140,179),(forward,180,len(h['incam_body_pose'])-1)]:
    audit=json.loads((donor/'contact_track_audit.json').read_text())
    rows={row['frame']:row for row in audit['frames']}
    if any(f not in rows for f in range(first,last+1)):raise ValueError('Incomplete closed contact span')
    d=dict(np.load(donor/'human_parameters.npz'))
    for name in ['scene.xml','object_motion.npz','retarget_receipt.json','human_surface_model.npz','human_surface_settings.json']:
        if hashlib.sha256((src/name).read_bytes()).digest()!=hashlib.sha256((donor/name).read_bytes()).digest():
            raise ValueError(f'Source/donor mismatch: {name}')
    for coord in ['incam','global']:
        for key in ['transl','global_orient','betas']:
            if not np.array_equal(h[coord+'_'+key],d[coord+'_'+key]):raise ValueError(f'Unexpected source change: {coord}_{key}')
    frames=np.arange(first,last+1)
    for f in frames:
        row=rows[int(f)]
        if row['maximum_anchor_error_m']>.002 or row['maximum_hand_object_penetration_m']>1e-8 or row['maximum_static_scene_penetration_m']>1e-8 or max(row['digit_gaps_m'])>.003:
            raise ValueError('Donor fitting gates failed')
        merged_rows.append(row)
    for coord in ['incam','global']:
        for field,indices in [('body_pose',arms),('other_pose',fingers)]:
            h[coord+'_'+field][np.ix_(frames,indices)]=d[coord+'_'+field][np.ix_(frames,indices)]
    receipts.append(dict(donor=str(donor),frame_range=[first,last],sha256=hashlib.sha256((donor/'human_parameters.npz').read_bytes()).hexdigest()))
for coord in ['incam','global']:
    for field,indices in [('body_pose',arms),('other_pose',fingers)]:
        mask=np.ones(h[coord+'_'+field].shape[1],bool);mask[indices]=False
        assert np.array_equal(h[coord+'_'+field][:,mask],original[coord+'_'+field][:,mask])
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLiteSmplN24
model=SmplxLiteSmplN24().eval()
for coord in ['incam','global']:
    result=[]
    for f in range(len(h['incam_body_pose'])):
        model.other_default_pose=torch.tensor(h[coord+'_other_pose'][f:f+1],dtype=torch.float32)
        with torch.no_grad():result.append(model(**{k:torch.tensor(h[coord+'_'+k][f:f+1],dtype=torch.float32) for k in ['body_pose','betas','global_orient','transl']}).numpy())
    h[coord+'_joints_smpl24']=np.concatenate(result)
dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','object_motion.npz','hand_model.json','manual_path_edits.json','human_surface_settings.json']:
    if (src/name).exists():shutil.copy2(src/name,dst/name)
for name in ['environment','human_surface_model.npz']:(dst/name).symlink_to((src/name).resolve(),target_is_directory=(src/name).is_dir())
if (src.parent/'shared_scene.json').exists():
    shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
np.savez(dst/'human_parameters.npz',**h);np.savez(dst/'contact_parameters_progress.npz',**h)
meta=json.loads((src/'retarget_receipt.json').read_text());motion=dict(np.load(src/'g1_motion.npz'))
motion['target_joints_zup']=h['incam_joints_smpl24']@np.array(meta['camera_to_robotworld_rotation']).T*meta['human_to_robot_scale']+meta['camera_position']
np.savez(dst/'g1_motion.npz',**motion)
(dst/'contact_track_progress.json').write_text(json.dumps(dict(candidate_only=True,frames=merged_rows,self_scene_temporal_audits_required=True),indent=2))
(dst/'assembled_surface_sequence.npz').symlink_to(a.sequence.resolve())
(dst/'merge_receipt.json').write_text(json.dumps(dict(candidate_only=True,source=str(src),donors=receipts,
    preserved_left_arm_and_other_parameters=True,robot_qpos_unchanged=True,
    sequence_sha256=hashlib.sha256(a.sequence.read_bytes()).hexdigest(),
    source_sha256=hashlib.sha256((src/'human_parameters.npz').read_bytes()).hexdigest(),
    independent_full_span_and_join_audits_required=True),indent=2))
print('CONTACT_MERGE_CANDIDATE_COMPLETE',len(merged_rows),flush=True)
