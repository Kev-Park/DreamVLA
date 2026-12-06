"""Source-spine posture candidate with fixed finger articulation and wrist poses.

This is an isolated pose test. A successful pose is not a validated trajectory.
"""
import argparse,json,shutil
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import belongs,kin

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame',type=int,required=True);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json']:
    if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True)
if (src.parent/'shared_scene.json').exists():shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
m=mujoco.MjModel.from_xml_path(str(dst/'scene.xml'));d=mujoco.MjData(m);m.geom_margin[:]=.004;m.pair_margin[:]=.004;m.opt.disableflags=0
motion=dict(np.load(src/'g1_motion.npz'));q=motion['qpos'].copy();seed=q[a.frame].copy();o=np.load(src/'object_motion.npz')
d.qpos[:]=seed;d.mocap_pos[0]=o['position'][a.frame];d.mocap_quat[0]=o['quaternion_wxyz'][a.frame];kin(m,d)
body=lambda name:mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,name)
pelvis=body('pelvis');torso=body('torso_link')
anchors=[body(s+n) for s in ['left','right'] for n in ['_wrist_yaw_link','_ankle_roll_link']]
positions=d.xpos[anchors].copy();rotations=d.xmat[anchors].reshape(-1,3,3).copy()
human=np.load(src/'human_parameters.npz');meta=json.loads((src/'retarget_receipt.json').read_text())
joints=human['incam_joints_smpl24'][a.frame]@np.array(meta['camera_to_robotworld_rotation']).T
up=joints[12]-joints[0];up/=np.linalg.norm(up)
joint_ids=[j for j in range(1,m.njnt) if '_hand_' not in (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) or '')]
active=np.r_[np.arange(6),[m.jnt_dofadr[j] for j in joint_ids]].astype(int)
lower=np.r_[[-.12]*3,[-.5]*3,[max(-.8,m.jnt_range[j,0]-seed[m.jnt_qposadr[j]]) for j in joint_ids]]
upper=np.r_[[.12]*3,[.5]*3,[min(.8,m.jnt_range[j,1]-seed[m.jnt_qposadr[j]]) for j in joint_ids]]
robot=np.array([belongs(m,int(b),pelvis) for b in m.geom_bodyid])
# Fixed-size pair residuals keep finite-difference dimensions stable as contacts change.
pairs={}
for g in range(m.ngeom):
    for h in range(g):
        if (robot[g] or robot[h]) and m.geom_contype[g] and m.geom_contype[h]:pairs[(h,g)]=len(pairs)
def pose(x):
    velocity=np.zeros(m.nv);velocity[active]=x;d.qpos[:]=seed;mujoco.mj_integratePos(m,d.qpos,velocity,1.);kin(m,d)
def residual(x):
    pose(x);values=[((d.xpos[anchors]-positions)*2000).ravel()]
    values.append(np.concatenate([Rotation.from_matrix(R@d.xmat[b].reshape(3,3).T).as_rotvec()*200 for b,R in zip(anchors,rotations)]))
    values.append((d.xmat[torso].reshape(3,3)[:,2]-up)*30)
    depths=np.zeros(len(pairs))
    for c in d.contact:
        key=tuple(sorted((int(c.geom1),int(c.geom2))))
        if key in pairs:depths[pairs[key]]=max(depths[pairs[key]],max(0.,.0001-float(c.dist)))
    values.extend([depths*1e5,x*.1]);return np.concatenate(values)
result=least_squares(residual,np.zeros(len(active)),bounds=(lower,upper),max_nfev=180,ftol=1e-9,xtol=1e-9,gtol=1e-9)
pose(result.x);q[a.frame]=d.qpos.copy()
depth=max([max(0.,-float(c.dist)) for c in d.contact if robot[c.geom1] or robot[c.geom2]]+[0.])
anchor_errors=np.linalg.norm(d.xpos[anchors]-positions,axis=1)
row=dict(frame=a.frame,candidate_only=True,full_motion_validated=False,source=str(src),optimizer_success=bool(result.success),evaluations=result.nfev,max_penetration_m=depth,anchor_position_errors_m=anchor_errors.tolist(),torso_source_angle_deg=float(np.degrees(np.arccos(np.clip(d.xmat[torso].reshape(3,3)[:,2]@up,-1,1)))),finger_angles_unchanged=True)
motion.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:])
np.savez(dst/'g1_motion.npz',**motion);(dst/'posture_polish.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
