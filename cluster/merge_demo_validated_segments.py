"""Merge explicitly covered candidate segments, then independently audit.

All source poses, object paths on covered intervals, scene/human provenance,
and overlapping boundaries must agree. Never fills missing frames from a seed.
"""
import argparse,json,shutil,hashlib,subprocess,sys
from pathlib import Path
import numpy as np,mujoco
from fit_demo_dreamcontrol_hands import kin

p=argparse.ArgumentParser();p.add_argument('reference',type=Path);p.add_argument('destination',type=Path);p.add_argument('--segment',nargs=3,action='append',required=True,metavar=('PATH','FIRST','LAST'));a=p.parse_args()
ref=a.reference.resolve();dst=a.destination.resolve();motion=dict(np.load(ref/'g1_motion.npz'));objects=np.load(ref/'object_motion.npz');q=np.empty_like(motion['qpos']);coverage=np.zeros(len(q),dtype=int);rows={};sources=[]
for path,first,last in a.segment:
 src=Path(path).resolve();first,last=int(first),int(last)
 if not 0<=first<=last<len(q):raise ValueError('Invalid segment interval')
 if (src/'wholebody_repair_audit.json').exists():
  audit=json.loads((src/'wholebody_repair_audit.json').read_text())
  if not audit['candidate_valid']:raise ValueError('Rejected source candidate')
  source_rows=audit['frames']
 elif (src/'segment_export.json').exists():
  export=json.loads((src/'segment_export.json').read_text())
  if not export['frame_range'][0]<=first<=last<=export['frame_range'][1]:raise ValueError('Outside validated export interval')
  source_rows=json.loads((src/'repair_rows.json').read_text())
 else:raise ValueError('Missing validated source or exported segment receipt')
 available={row['frame']:row for row in source_rows};sq=np.load(src/'g1_motion.npz')['qpos'];so=np.load(src/'object_motion.npz')
 for name in ['scene.xml','human_parameters.npz','retarget_receipt.json']:
  if hashlib.sha256((ref/name).read_bytes()).digest()!=hashlib.sha256((src/name).read_bytes()).digest():raise ValueError('Provenance mismatch: '+name)
 for name in ['position','quaternion_wxyz']:
  if not np.allclose(objects[name][first:last+1],so[name][first:last+1],atol=1e-12,rtol=0):raise ValueError('Object trajectory mismatch on covered interval')
 for f in range(first,last+1):
  if f not in available:raise ValueError('Missing validated frame')
  row=available[f]
  if row['max_penetration_m']>1e-8 or row['foot_error_m']>.005 or row['grip_error_m']>.005:raise ValueError('Invalid frame receipt')
  if coverage[f] and not np.allclose(q[f],sq[f],atol=1e-9,rtol=0):raise ValueError('Discontinuous overlapping pose')
  q[f]=sq[f];coverage[f]+=1;rows[f]=row
 sources.append(dict(path=str(src),frame_range=[first,last],motion_sha256=hashlib.sha256((src/'g1_motion.npz').read_bytes()).hexdigest()))
if not (coverage>0).all() or not np.isfinite(q).all():raise ValueError('Incomplete or nonfinite merged motion')
dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','object_motion.npz','hand_model.json','manual_path_edits.json','approach_guide.npz','route_adjustment.json']:
 if (ref/name).exists():shutil.copy2(ref/name,dst/name)
(dst/'environment').symlink_to((ref/'environment').resolve(),target_is_directory=True);shutil.copy2(ref.parent/'shared_scene.json',dst.parent/'shared_scene.json')
m=mujoco.MjModel.from_xml_path(str(dst/'scene.xml'));d=mujoco.MjData(m);positions=[]
for pose in q:d.qpos[:]=pose;kin(m,d);positions.append(d.xpos.copy())
motion.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:],body_positions=np.array(positions));np.savez(dst/'g1_motion.npz',**motion)
(dst/'repair_rows.json').write_text(json.dumps([rows[f] for f in range(len(q))],indent=2));(dst/'merge_receipt.json').write_text(json.dumps(dict(reference=str(ref),sources=sources,coverage=coverage.tolist(),candidate_only=True,viewer_promoted=False),indent=2))
subprocess.run([sys.executable,str(Path(__file__).with_name('audit_demo_trajectory_collisions.py')),str(dst)],check=True)
if not json.loads((dst/'dense_collision_audit.json').read_text())['geometry_pass']:raise RuntimeError('Merged geometry failed')
print('MERGED_GEOMETRY_PASS_GRASP_AND_VISUAL_REVIEW_PENDING',flush=True)
