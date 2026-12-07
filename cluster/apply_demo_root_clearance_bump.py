"""Apply a bounded submillimetre clearance edit, then re-audit the full track."""
import argparse,json,shutil,subprocess,sys,hashlib
from pathlib import Path
import numpy as np,mujoco
from fit_demo_dreamcontrol_hands import kin
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame-range',type=int,nargs=2,required=True);p.add_argument('--displacement',type=float,nargs=3,required=True);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();delta=np.array(a.displacement);first,last=a.frame_range
if not np.isfinite(delta).all() or np.linalg.norm(delta)>.0001:raise ValueError('Clearance bump is limited to 0.1 mm')
motion=dict(np.load(src/'g1_motion.npz'));q=motion['qpos'].copy()
if not 0<=first<last<len(q):raise ValueError('Invalid frame interval')
dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','object_motion.npz','hand_model.json','manual_path_edits.json']:
 if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True)
if (src.parent/'shared_scene.json').exists():shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
weights=np.sin(np.pi*np.linspace(0,1,last-first+1))**2;weights[[0,-1]]=0;q[first:last+1,:3]+=weights[:,None]*delta
m=mujoco.MjModel.from_xml_path(str(dst/'scene.xml'));d=mujoco.MjData(m);positions=[]
for pose in q:d.qpos[:]=pose;kin(m,d);positions.append(d.xpos.copy())
motion.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:],body_positions=np.array(positions));np.savez(dst/'g1_motion.npz',**motion)
(dst/'clearance_bump.json').write_text(json.dumps(dict(source=str(src),source_motion_sha256=hashlib.sha256((src/'g1_motion.npz').read_bytes()).hexdigest(),frame_range=[first,last],displacement_m=delta.tolist(),weights=weights.tolist(),candidate_only=True,viewer_promoted=False),indent=2))
scripts=Path(__file__).resolve().parent
subprocess.run([sys.executable,str(scripts/'audit_demo_trajectory_collisions.py'),str(dst)],check=True)
if not json.loads((dst/'dense_collision_audit.json').read_text())['geometry_pass']:raise RuntimeError('Clearance candidate failed full geometry audit')
settings=json.loads((dst/'manual_path_edits.json').read_text())
subprocess.run([sys.executable,str(scripts/'audit_demo_grasp_sequence.py'),str(dst),'--frame-range',str(settings['contact_frame']),str(settings.get('release_start',len(q))-1)],check=True)
if json.loads((dst/'grasp_sequence_audit.json').read_text())['gravity_failures']:raise RuntimeError('Clearance candidate failed grasp support audit')
print('CLEARANCE_CANDIDATE_FULL_AUDITS_PASS',flush=True)
