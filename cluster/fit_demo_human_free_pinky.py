"""Fit only the right pinky to a failed IPC surface; preserve grasp digits.

This produces a candidate, not a contact or collision certificate. The thumb,
index, middle, wrist, body, object and robot parameters remain unchanged.
"""
import argparse,json,os,shutil,sys
from pathlib import Path
import numpy as np
import torch
from demo_human_surface import load_surface

p=argparse.ArgumentParser()
p.add_argument('source',type=Path);p.add_argument('progress',type=Path)
p.add_argument('destination',type=Path);p.add_argument('--frame',type=int,required=True)
p.add_argument('--start-frame',type=int,required=True)
p.add_argument('--include-ring',action='store_true',help='Also fit the unused ring finger while preserving thumb/index/middle contact')
a=p.parse_args()
src=a.source.resolve();progress=a.progress.resolve();dst=a.destination.resolve()
h=dict(np.load(src/'human_parameters.npz'))
assert 0<=a.start_frame<a.frame<len(h['incam_body_pose'])
torch.set_num_threads(1)
root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src)
params={k:torch.tensor(h['incam_'+k][a.frame:a.frame+1]) for k in ['body_pose','betas','global_orient','transl']}
other=torch.tensor(h['incam_other_pose'][a.frame:a.frame+1])
model.other_default_pose=other
with torch.no_grad():base=model(**params)[0]
target=torch.tensor(np.load(progress)['positions'],dtype=base.dtype)
stop=90 if a.include_ring else 81
labels=model.lbs_weights.argmax(1);mask=torch.isin(labels,torch.tensor(list(range(46,52 if a.include_ring else 49))))
delta=torch.zeros(stop-72,requires_grad=True);opt=torch.optim.Adam([delta],lr=.008)
best=None
for iteration in range(350):
    opt.zero_grad();pose=other.clone();pose[:,72:stop]+=delta
    model.other_default_pose=pose;pred=model(**params)[0]
    loss=((pred[mask]-target[mask])**2).sum(1).mean()+1e-5*(delta**2).sum()
    if best is None or loss.item()<best[0]:best=(loss.item(),delta.detach().clone())
    loss.backward();opt.step()
    with torch.no_grad():delta.clamp_(-.35,.35)
delta=best[1].numpy()
t=np.clip((np.arange(len(h['incam_body_pose']))-a.start_frame)/(a.frame-a.start_frame),0,1)
gain=t*t*(3-2*t)
for coord in ['incam','global']:
    key=coord+'_other_pose';old=h[key];h[key]=old.copy()
    h[key][:,72:stop]+=gain[:,None]*delta
    assert np.array_equal(h[key][:,:72],old[:,:72]) and np.array_equal(h[key][:,stop:],old[:,stop:])
dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json','human_surface_settings.json']:
    if (src/name).exists():shutil.copy2(src/name,dst/name)
for name in ['environment','human_surface_model.npz']:
    (dst/name).symlink_to((src/name).resolve(),target_is_directory=(src/name).is_dir())
if (src.parent/'shared_scene.json').exists():shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
np.savez(dst/'human_parameters.npz',**h)
report=dict(source=str(src),frame=a.frame,onset=a.start_frame,pinky_delta_rad=delta[:9].tolist(),ring_delta_rad=delta[9:].tolist() if a.include_ring else None,candidate_only=True,independent_contact_scene_and_self_checks_required=True,thumb_index_middle_wrist_body_and_robot_unchanged=True)
(dst/'pinky_correction.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
