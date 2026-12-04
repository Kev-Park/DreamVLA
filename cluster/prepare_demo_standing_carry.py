"""Preserve the cleared reach and prepare a standing bottle-carry refinement."""
from pathlib import Path
import argparse,json,shutil
import numpy as np
from fit_demo_dreamcontrol_hands import write
p=argparse.ArgumentParser();p.add_argument('--clip',type=int,required=True);a=p.parse_args();c=a.clip
b=Path.home()/'kevin/eval_videos';src=b/f'demo_reconstruction_v12_carry2/clip{c:02d}';dst=b/f'demo_reconstruction_v12_standing_carry_seeds/clip{c:02d}';dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json']:
 if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True);shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
o=np.load(dst/'object_motion.npz');start=int(np.flatnonzero(o['position'][:,2]>.25)[0]);s=json.loads((dst/'manual_path_edits.json').read_text());s.update(repair_start_frame=start,carry_refinement='Recover standing pelvis height and upright torso as the bottle rises, preserving the cleared approach');write(dst/'manual_path_edits.json',s);print('STANDING_CARRY_START',c,start,flush=True)
