"""Seed a clip-specific cylindrical grasp; retain source object and scene data.

Azimuth changes exploit cylindrical symmetry only. The arm IK is merely an
initializer: whole-body collision, support and grasp audits remain mandatory.
"""
import argparse,json,shutil
from pathlib import Path
import numpy as np,mujoco
from scipy.optimize import least_squares,minimize_scalar
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import kin

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('grasp',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame',type=int,required=True);p.add_argument('--azimuth-deg',type=float);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json','approach_guide.npz']:
 if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True)
shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
m=mujoco.MjModel.from_xml_path(str(dst/'scene.xml'));d=mujoco.MjData(m)
motion=dict(np.load(src/'g1_motion.npz'));objects=np.load(src/'object_motion.npz');f=a.frame;d.qpos[:]=motion['qpos'][f];kin(m,d)
w=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'right_wrist_yaw_link');oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object')
for g in np.flatnonzero(m.geom_bodyid==oid):
 if m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_CYLINDER or np.linalg.norm(m.geom_pos[g,:2])>1e-8 or not np.allclose(m.geom_quat[g],[1,0,0,0]):raise ValueError('Azimuth requires coaxial cylinders')
grasp=json.loads(a.grasp.read_text());grasp=grasp.get('best',grasp)
if grasp['max_penetration_m']>1e-8 or grasp['static_wrench_residual']>1e-6:raise ValueError('Unvalidated isolated grasp')
relative=Rotation.from_quat(np.array(grasp['object_quaternion_in_wrist'])[[1,2,3,0]]).as_matrix();world=Rotation.from_quat(objects['quaternion_wxyz'][f,[1,2,3,0]]).as_matrix();observed=d.xmat[w].reshape(3,3).copy()
def desired(angle):return world@Rotation.from_euler('z',angle).as_matrix()@relative.T
def discrepancy(angle):return np.linalg.norm(Rotation.from_matrix(desired(angle)@observed.T).as_rotvec())
angle=np.deg2rad(a.azimuth_deg) if a.azimuth_deg is not None else minimize_scalar(discrepancy,bounds=(-np.pi,np.pi),method='bounded').x
grasp['object_quaternion_in_wrist']=Rotation.from_matrix(relative@Rotation.from_euler('z',-angle).as_matrix()).as_quat()[[3,0,1,2]].tolist()
grasp['azimuth_adjustment_deg']=float(np.rad2deg(angle));(dst/'supported_grasp.json').write_text(json.dumps(grasp,indent=2))
targetR=desired(angle);target=objects['position'][f]-targetR@np.array(grasp['object_center_in_wrist'])
joints=[j for j in range(1,m.njnt) if (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) or '').startswith('right_') and any(k in mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) for k in ['shoulder','elbow','wrist'])]
adr=m.jnt_qposadr[joints];lo=m.jnt_range[joints,0];hi=m.jnt_range[joints,1];seed=np.clip(d.qpos[adr],lo+1e-8,hi-1e-8)
def error(x):
 d.qpos[adr]=x;kin(m,d)
 return np.r_[10*(d.xpos[w]-target),Rotation.from_matrix(targetR@d.xmat[w].reshape(3,3).T).as_rotvec(),.001*(x-seed)]
fit=least_squares(error,seed,bounds=(lo,hi),max_nfev=300);d.qpos[adr]=fit.x
for j,value in zip(range(37,44),grasp['finger_qpos']):d.qpos[m.jnt_qposadr[j]]=value
motion['qpos'][f]=d.qpos;motion['root_translation']=motion['qpos'][:,:3];motion['root_quaternion_wxyz']=motion['qpos'][:,3:7];motion['joint_positions']=motion['qpos'][:,7:]
positions=[]
for q in motion['qpos']:d.qpos[:]=q;kin(m,d);positions.append(d.xpos.copy())
motion['body_positions']=np.array(positions);np.savez(dst/'g1_motion.npz',**motion)
settings=json.loads((dst/'manual_path_edits.json').read_text());settings['grasp_candidate']=str(dst/'supported_grasp.json');(dst/'manual_path_edits.json').write_text(json.dumps(settings,indent=2))
(dst/'supported_seed_receipt.json').write_text(json.dumps(dict(source=str(src),grasp=str(a.grasp),frame=f,azimuth_deg=float(np.rad2deg(angle)),ik_cost=float(fit.cost),candidate_only=True,object_path_unchanged=True),indent=2))
