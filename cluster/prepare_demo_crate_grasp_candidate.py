"""Apply a separately searched grasp to an isolated full-body candidate."""
import argparse,json,shutil
from pathlib import Path
import numpy as np,mujoco
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('grasp',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame',type=int,required=True);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();grasp=json.loads(a.grasp.read_text());dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','object_motion.npz','hand_model.json','manual_path_edits.json','object_scene_audit.json','approach_wrist_targets.npz']:
 if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True);shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
(dst/'bimanual_grasp_candidate.json').write_text(json.dumps(grasp,indent=2));settings=json.loads((dst/'manual_path_edits.json').read_text());settings['bimanual_grasp_candidate']=str(dst/'bimanual_grasp_candidate.json');(dst/'manual_path_edits.json').write_text(json.dumps(settings,indent=2))
m=mujoco.MjModel.from_xml_path(str(dst/'scene.xml'));d=mujoco.MjData(m);motion=dict(np.load(src/'g1_motion.npz'));q=motion['qpos'].copy()
for side,start in [('left',23),('right',37)]:q[a.frame,m.jnt_qposadr[list(range(start,start+7))]]=grasp[side]['finger_qpos']
positions=[]
for pose in q:d.qpos[:]=pose;mujoco.mj_kinematics(m,d);positions.append(d.xpos.copy())
motion.update(qpos=q,joint_positions=q[:,7:],body_positions=np.array(positions));np.savez(dst/'g1_motion.npz',**motion)
(dst/'grasp_application.json').write_text(json.dumps(dict(source=str(src),grasp=str(a.grasp.resolve()),frame=a.frame,candidate_only=True,wholebody_validation_required=True),indent=2))
