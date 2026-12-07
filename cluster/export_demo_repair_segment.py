"""Export only an explicitly validated segment from a stopped candidate fit."""
import argparse,json,shutil,hashlib,io
from pathlib import Path
import numpy as np,mujoco
from fit_demo_dreamcontrol_hands import kin

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame-range',type=int,nargs=2,required=True);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();first,last=sorted(a.frame_range)
rows=json.loads((src/'repair_rows.json').read_text());selected=[r for r in rows if first<=r['frame']<=last]
if sorted(r['frame'] for r in selected)!=list(range(first,last+1)):raise ValueError('Segment has missing or duplicate fitted frames')
for row in selected:
 if row['max_penetration_m']>1e-8 or row['foot_error_m']>.005 or row['grip_error_m']>.005:raise ValueError(f"Unvalidated frame {row['frame']}")
archive=src/'repair_failed_frame.npz'
if not archive.exists():archive=src/'repair_progress.npz'
snapshot=archive.read_bytes();saved=np.load(io.BytesIO(snapshot))
if 'failed_frame' in saved:
 if first<=int(saved['failed_frame'])<=last:raise ValueError('Failed frame lies inside export range')
else:
 if not set(range(first,last+1)).issubset(set(saved['fitted_frames'].tolist())):raise ValueError('Snapshot lacks validated frame coverage')
dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','object_motion.npz','hand_model.json','manual_path_edits.json','approach_guide.npz','object_scene_audit.json','bimanual_grasp_candidate.json']:
 if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True)
if (src.parent/'shared_scene.json').exists():shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
motion=dict(np.load(src/'g1_motion.npz'));q=motion['qpos'].copy();q[first:last+1]=saved['qpos'][first:last+1]
m=mujoco.MjModel.from_xml_path(str(dst/'scene.xml'));d=mujoco.MjData(m);positions=[]
for pose in q:
 d.qpos[:]=pose;kin(m,d);positions.append(d.xpos.copy())
motion.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:],body_positions=np.array(positions))
np.savez(dst/'g1_motion.npz',**motion)
(dst/'repair_rows.json').write_text(json.dumps(selected,indent=2))
receipt=dict(source=str(src),frame_range=[first,last],full_sequence=False,independent_audit_required=True,other_frames_unvalidated=True,checkpoint_archive=str(archive),checkpoint_archive_sha256=hashlib.sha256(snapshot).hexdigest())
(dst/'segment_export.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
