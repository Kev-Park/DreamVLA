"""Create a smooth, explicitly recorded small object-path clearance candidate."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frames',type=int,nargs=2,required=True);p.add_argument('--offset',type=float,nargs=3,required=True);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();first,last=a.frames
objects=dict(np.load(src/'object_motion.npz'));original=objects['position'].copy();offset=np.array(a.offset)
if not 0<=first<last<len(original) or np.linalg.norm(offset)>.01:raise ValueError('Invalid bounded clearance adjustment')
dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','hand_model.json','manual_path_edits.json','approach_guide.npz','human_surface_settings.json']:
 if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True);shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
t=np.clip((np.arange(len(original))-first)/(last-first),0,1);blend=t*t*(3-2*t);objects['position']=original+blend[:,None]*offset
np.savez(dst/'object_motion.npz',**objects)
(dst/'route_adjustment.json').write_text(json.dumps(dict(source=str(src),frames=[first,last],additional_offset_m=offset.tolist(),maximum_shift_m=float(np.linalg.norm(offset)),unchanged_through_frame=first,candidate_only=True,full_refit_and_audits_required=True),indent=2))
