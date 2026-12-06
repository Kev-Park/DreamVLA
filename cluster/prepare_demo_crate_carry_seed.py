"""Initialize a carry endpoint from the standing stance, not a trapped crouch."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from fit_demo_dreamcontrol_hands import write
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
src=a.source;dst=a.destination;dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json']:
 if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True);shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
motion=dict(np.load(src/'g1_motion.npz'));q=motion['qpos'].copy();q[-1]=q[0];motion['qpos']=q
np.savez(dst/'g1_motion.npz',**motion)
s=json.loads((src/'manual_path_edits.json').read_text());s['carry_seed']='Standing stance at final frame; original scene/object trajectory retained';write(dst/'manual_path_edits.json',s)
print('CARRY_FRAME',len(q)-1,flush=True)
