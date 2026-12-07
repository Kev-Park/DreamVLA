"""Fit both sides of an accepted keypose, merge exact coverage, audit output.

No viewer promotion. Any worker failure or inconsistent overlap aborts the
merge, preserving every candidate and log for inspection.
"""
import argparse,json,os,sys,subprocess,shutil,hashlib
from pathlib import Path
import numpy as np,mujoco
from fit_demo_dreamcontrol_hands import kin

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame',type=int,required=True);p.add_argument('--cores',type=int,nargs=2,required=True);a=p.parse_args()
src=a.source.resolve();out=a.destination.resolve();out.mkdir(parents=True,exist_ok=False)
receipt=json.loads((src/'wholebody_repair_audit.json').read_text())
if not receipt['candidate_valid'] or receipt['only_frame']!=a.frame:raise ValueError('Requires an accepted keypose receipt')
motion=dict(np.load(src/'g1_motion.npz'));count=len(motion['qpos']);scripts=Path(__file__).resolve().parent
jobs=[]
for tag,end,core in [('reverse',0,a.cores[0]),('forward',count-1,a.cores[1])]:
 dst=out/tag/src.name;log=(out/(tag+'.log')).open('w')
 command=['taskset','-c',str(core),sys.executable,str(scripts/'repair_demo_wholebody.py'),str(src),str(dst),'--frame-range',str(a.frame),str(end)]
 child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT);jobs.append((tag,dst,child,log))
 (out/(tag+'_process.json')).write_text(json.dumps(dict(pid=child.pid,command=command),indent=2))
results=[]
for tag,dst,child,log in jobs:
 code=child.wait();log.close();results.append(dict(segment=tag,exit_code=code));print(results[-1],flush=True)
(out/'worker_results.json').write_text(json.dumps(results,indent=2))
if any(row['exit_code']!=0 for row in results):raise RuntimeError('Segment failed; outputs retained, no merge')
q=np.empty_like(motion['qpos']);coverage=np.zeros(count,dtype=int);merged_rows={}
for tag,dst,_,_ in jobs:
 audit=json.loads((dst/'wholebody_repair_audit.json').read_text())
 if not audit['candidate_valid']:raise ValueError('Rejected segment')
 segment=np.load(dst/'g1_motion.npz')['qpos']
 for name in ['scene.xml','object_motion.npz','human_parameters.npz','manual_path_edits.json']:
  if hashlib.sha256((src/name).read_bytes()).digest()!=hashlib.sha256((dst/name).read_bytes()).digest():raise ValueError('Segment provenance mismatch: '+name)
 for row in audit['frames']:
  f=row['frame']
  if coverage[f] and not np.allclose(q[f],segment[f],atol=1e-9,rtol=0):raise ValueError('Overlapping keypose changed between segments')
  q[f]=segment[f];coverage[f]+=1;merged_rows[f]=row
if not (coverage>0).all():raise ValueError('Missing fitted frames')
dst=out/'merged'/src.name;dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','object_motion.npz','hand_model.json','manual_path_edits.json','approach_guide.npz']:
 if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True)
if (src.parent/'shared_scene.json').exists():shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
m=mujoco.MjModel.from_xml_path(str(dst/'scene.xml'));d=mujoco.MjData(m);positions=[]
for pose in q:d.qpos[:]=pose;kin(m,d);positions.append(d.xpos.copy())
motion.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:],body_positions=np.array(positions));np.savez(dst/'g1_motion.npz',**motion)
(dst/'repair_rows.json').write_text(json.dumps([merged_rows[f] for f in range(count)],indent=2))
(dst/'merge_receipt.json').write_text(json.dumps(dict(source=str(src),coverage=coverage.tolist(),candidate_only=True,viewer_promoted=False),indent=2))
subprocess.run(['taskset','-c',str(a.cores[0]),sys.executable,str(scripts/'audit_demo_trajectory_collisions.py'),str(dst)],check=True)
audit=json.loads((dst/'dense_collision_audit.json').read_text())
if not audit['geometry_pass']:raise RuntimeError('Merged trajectory failed dense geometry audit')
print('FULL_BOTTLE_GEOMETRY_PASSED_VISUAL_AND_GRASP_REVIEW_REQUIRED',flush=True)
