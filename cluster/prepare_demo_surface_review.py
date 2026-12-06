"""Attach a candidate parametric surface to an isolated motion review folder."""
import argparse,shutil,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('surface',type=Path);p.add_argument('destination',type=Path);p.add_argument('--skinning',choices=['linear','dual_quaternion'],default='linear');a=p.parse_args()
a.destination.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','source_frame.json']:
 if (a.source/name).exists():shutil.copy2(a.source/name,a.destination/name)
(a.destination/'environment').symlink_to((a.source/'environment').resolve(),target_is_directory=True)
(a.destination/'human_surface_model.npz').symlink_to(a.surface.resolve())
(a.destination/'human_surface_settings.json').write_text(json.dumps(dict(skinning=a.skinning,candidate_only=True)))
