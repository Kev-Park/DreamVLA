"""Keep the crate in front of the trunk instead of intersecting the right hip."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import write
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
src=a.source;dst=a.destination;dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json']:
 if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True);shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
motion=dict(np.load(src/'g1_motion.npz'));q=motion['qpos'].copy();q[-1]=q[0];motion['qpos']=q
obj=dict(np.load(src/'object_motion.npz'));original=obj['position'].copy()
forward=Rotation.from_quat(q[0,[4,5,6,3]]).as_matrix()[:2,0];forward/=np.linalg.norm(forward)
target=q[0,:2]+forward*.45
blend=np.clip((original[:,2]-original[0,2])/(original[-1,2]-original[0,2]),0,1);blend=blend*blend*(3-2*blend)
obj['position'][:,:2]=original[:,:2]*(1-blend[:,None])+target*blend[:,None]
np.savez(dst/'g1_motion.npz',**motion);np.savez(dst/'object_motion.npz',**obj)
s=json.loads((src/'manual_path_edits.json').read_text());s['front_carry_correction']=dict(endpoint_xy=target.tolist(),forward_distance_m=.45,pickup_unchanged=True,lift_height_and_timing_unchanged=True);write(dst/'manual_path_edits.json',s)
print('FRONT_CARRY',s['front_carry_correction'],flush=True)
