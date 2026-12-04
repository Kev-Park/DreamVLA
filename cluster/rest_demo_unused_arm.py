"""Choose a consistent unused-arm rest pose by checking the full motion."""
from pathlib import Path
import itertools,shutil,json
import numpy as np,mujoco
from fit_demo_dreamcontrol_hands import kin,write,belongs
B=Path.home()/'kevin/eval_videos';src=B/'demo_reconstruction_v12_projected2/clip03';dst=B/'demo_reconstruction_v12_restarm/clip03';dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json']:shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True);shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
m=mujoco.MjModel.from_xml_path(str(dst/'scene.xml'));m.opt.disableflags=0;d=mujoco.MjData(m);motion=dict(np.load(dst/'g1_motion.npz'));obj=dict(np.load(dst/'object_motion.npz'));q=motion['qpos'].copy();p=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'pelvis');robot=[belongs(m,int(b),p) for b in m.geom_bodyid];oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object')
names=['left_shoulder_pitch_joint','left_shoulder_roll_joint','left_shoulder_yaw_joint','left_elbow_joint','left_wrist_roll_joint','left_wrist_pitch_joint','left_wrist_yaw_joint'];qi=[m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n)] for n in names];fingers=[m.jnt_qposadr[j] for j in range(1,m.njnt) if (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) or '').startswith('left_hand_')]
candidates=[]
for pitch,roll,elbow in itertools.product([-.4,0.,.4],[.35,.6,.85],[.3,.65,1.]):
 pose=[pitch,roll,0,elbow,0,0,0];worst=0;total=0
 for f in range(len(q)):
  d.qpos[:]=q[f];d.qpos[qi]=pose;d.qpos[fingers]=0;d.mocap_pos[0]=obj['position'][f];d.mocap_quat[0]=obj['quaternion_wxyz'][f];kin(m,d)
  for c in d.contact:
   if c.dist<0 and (robot[c.geom1] or robot[c.geom2] or m.geom_bodyid[c.geom1]==oid or m.geom_bodyid[c.geom2]==oid):worst=max(worst,-float(c.dist));total+=float(c.dist*c.dist)
 candidates.append(dict(pose=pose,max_depth_m=worst,total=total));print(candidates[-1],flush=True)
# Prefer minimum clearance violation, then compact relaxed configuration.
best=min(candidates,key=lambda x:(x['max_depth_m']>.0001,x['total'],sum(v*v for v in x['pose'])))
q[:,qi]=best['pose'];q[:,fingers]=0;positions=[]
for f in range(len(q)):d.qpos[:]=q[f];kin(m,d);positions.append(d.xpos.copy())
motion.update(qpos=q,joint_positions=q[:,7:],body_positions=np.array(positions));np.savez(dst/'g1_motion.npz',**motion);write(dst/'rest_arm_review.json',dict(selected=best,candidates=candidates,joint_names=names,reason='Unused left arm in one-handed floor bottle pickup; eliminate hip crossings without changing the reach or object path',visual_review_required=True));print('REST_ARM_COMPLETE',best,flush=True)
