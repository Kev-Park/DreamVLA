"""Create an isolated one-frame fitting diagnostic, retaining source provenance."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame',type=int,required=True);a=p.parse_args();src=a.source;dst=a.destination/'input'/src.name;dst.mkdir(parents=True,exist_ok=False)
n=len(np.load(src/'human_parameters.npz')['incam_body_pose'])
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','hand_model.json','manual_path_edits.json']:
 if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True);shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
for name in ['human_parameters.npz','g1_motion.npz','object_motion.npz']:
 data=dict(np.load(src/name));np.savez(dst/name,**{k:v[a.frame:a.frame+1] if v.ndim and len(v)==n else v for k,v in data.items()})
ref=src.parents[1]/'demo_reconstruction_v12_review2'/src.name/'human_parameters.npz';target=a.destination/'demo_reconstruction_v12_review2'/src.name;target.mkdir(parents=True);data=dict(np.load(ref));np.savez(target/'human_parameters.npz',**{k:v[a.frame:a.frame+1] if v.ndim and len(v)==n else v for k,v in data.items()})
(a.destination/'source_frame.json').write_text(json.dumps(dict(source=str(src),frame=a.frame,diagnostic_only=True),indent=2));print(dst,flush=True)
