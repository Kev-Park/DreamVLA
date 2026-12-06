"""Attach a candidate parametric surface to an isolated motion review folder."""
import argparse,shutil,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('surface',type=Path);p.add_argument('destination',type=Path);p.add_argument('--skinning',choices=['linear','dual_quaternion'],default='linear');a=p.parse_args()
a.destination.mkdir(parents=True,exist_ok=False)
donor=a.source
if not (donor/'scene.xml').exists():
 donor=a.source.parents[1]/'input'/a.source.name
 if not (donor/'scene.xml').exists():raise FileNotFoundError('Surface review needs full scene metadata')
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','source_frame.json']:
 source=a.source/name if (a.source/name).exists() else donor/name
 if source.exists():shutil.copy2(source,a.destination/name)
(a.destination/'environment').symlink_to((donor/'environment').resolve(),target_is_directory=True)
(a.destination/'human_surface_model.npz').symlink_to(a.surface.resolve())
(a.destination/'human_surface_settings.json').write_text(json.dumps(dict(skinning=a.skinning,pose_correctives=a.skinning=='linear',candidate_only=True)))
