"""Seed a diagnostic isolated pose from a known preceding validated posture."""
import argparse,json,shutil
from pathlib import Path
import numpy as np,mujoco
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--seed-frame',type=int,required=True);p.add_argument('--target-frame',type=int,required=True);p.add_argument('--pose-source',type=Path);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();motion=dict(np.load(src/'g1_motion.npz'));q=motion['qpos'].copy()
pose_source=a.pose_source.resolve() if a.pose_source else src;seed=np.load(pose_source/'g1_motion.npz')['qpos']
if not 0<=a.seed_frame<len(seed) or not 0<=a.target_frame<len(q):raise ValueError('Frame outside motion')
if a.pose_source:
    models=[mujoco.MjModel.from_xml_path(str(folder/'scene.xml')) for folder in [src,pose_source]]
    names=[[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,i) for i in range(m.njnt)] for m in models]
    if names[0]!=names[1] or models[0].nq!=models[1].nq:raise ValueError('Pose source joint layout mismatch')
dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','object_motion.npz','hand_model.json','manual_path_edits.json','object_scene_audit.json','bimanual_grasp_candidate.json','approach_wrist_targets.npz']:
    if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True)
if (src.parent/'shared_scene.json').exists():shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
q[a.target_frame]=seed[a.seed_frame];motion.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:]);motion.pop('body_positions',None)
np.savez(dst/'g1_motion.npz',**motion)
receipt=dict(diagnostic_only=True,trajectory_valid=False,source=str(src),seed_frame=a.seed_frame,target_frame=a.target_frame,purpose='Distinguish isolated pose feasibility from bounded transition feasibility; all geometry/contact audits still required')
receipt['pose_source']=str(pose_source)
(dst/'isolated_pose_seed.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
