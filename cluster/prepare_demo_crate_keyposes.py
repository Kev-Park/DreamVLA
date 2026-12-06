"""Continuous seed through separately collision-checked pickup and carry poses."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from fit_demo_dreamcontrol_hands import write
p=argparse.ArgumentParser();p.add_argument('carry',type=Path);p.add_argument('pickup',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
src=a.carry;dst=a.destination;dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json']:
 if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True);shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
s=json.loads((src/'manual_path_edits.json').read_text());m=dict(np.load(src/'g1_motion.npz'));o=np.load(src/'object_motion.npz');q=m['qpos'].copy();contact=s['contact_frame'];start=s['approach_start']
keys=[q[0].copy(),np.load(a.pickup/'g1_motion.npz')['qpos'][contact],q[-1].copy()]
for f in range(len(q)):
 if f<=contact:
  blend=float(np.clip((f-start)/(contact-start),0,1));blend=blend*blend*(3-2*blend);left,right=keys[:2]
 else:
  blend=float(np.clip((o['position'][f,2]-o['position'][0,2])/(o['position'][-1,2]-o['position'][0,2]),0,1));left,right=keys[1:]
 q[f]=left*(1-blend)+right*blend
 q[f,3:7]=Slerp([0,1],Rotation.from_quat(np.stack((left[[4,5,6,3]],right[[4,5,6,3]]))))([blend]).as_quat()[0,[3,0,1,2]]
m['qpos']=q;np.savez(dst/'g1_motion.npz',**m)
s.update(repair_start_frame=0,prepared_bilateral_approach=True,keypose_seed='Validated bilateral pickup and front-of-trunk carry; full motion still requires repair/audit');s.pop('repair_end_frame',None);write(dst/'manual_path_edits.json',s)
