"""Copy an audited robot object route into a separate human candidate.

Human articulation is unchanged; self-surface caches can be checked for reuse.
Hand/object contact and scene clearance must be revalidated on the new route.
"""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('human',type=Path);p.add_argument('robot',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
src=a.human.resolve();robot=a.robot.resolve();dst=a.destination.resolve()
for name in ['scene.xml','scene_parameters.json']:
    if (src/name).read_bytes()!=(robot/name).read_bytes():raise ValueError('Scene mismatch: '+name)
x=json.loads((src/'retarget_receipt.json').read_text());y=json.loads((robot/'retarget_receipt.json').read_text())
for key in ['camera_to_robotworld_rotation','camera_position','human_to_robot_scale']:
    if x[key]!=y[key]:raise ValueError('Human world transform mismatch: '+key)
old=np.load(src/'object_motion.npz');new=np.load(robot/'object_motion.npz')
for key in ['time','quaternion_wxyz']:
    if not np.array_equal(old[key],new[key]):raise ValueError('Object timing/orientation differs: '+key)
if old['position'].shape!=new['position'].shape:raise ValueError('Object frame count differs')
distance=np.linalg.norm(old['position']-new['position'],axis=1);changed=np.flatnonzero(distance>1e-10)
dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','hand_model.json','manual_path_edits.json','human_surface_settings.json']:
    if (src/name).exists():shutil.copy2(src/name,dst/name)
for name in ['environment','human_surface_model.npz']:
    if (src/name).exists():(dst/name).symlink_to((src/name).resolve(),target_is_directory=(src/name).is_dir())
if (src.parent/'shared_scene.json').exists():shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
shutil.copy2(robot/'object_motion.npz',dst/'object_motion.npz')
receipt=dict(candidate_only=True,human_source=str(src),object_route_source=str(robot),human_parameters_unchanged=True,scene_unchanged=True,object_orientation_and_timing_unchanged=True,changed_frames=changed.tolist(),maximum_object_displacement_m=float(distance.max()),human_contact_and_scene_audits_required=True,robot_trajectory_not_merged=True)
receipt['object_motion_sha256']=hashlib.sha256((dst/'object_motion.npz').read_bytes()).hexdigest()
(dst/'object_route_reconciliation.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
