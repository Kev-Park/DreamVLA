"""Build a short kinematic candidate while exactly transporting a saved grasp.

Only leg articulation solves for stationary feet after transporting the root.
This isolates wrist drift from reachability. Independent dense geometry and
gravity audits are required; nothing is promoted or substituted automatically.
"""
import argparse,json,shutil
from pathlib import Path
import mujoco,numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import kin,belongs
from demo_box_separation import stable_contacts
from demo_grasp_contacts import gravity_supported
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
p.add_argument('--frame-range',nargs=2,type=int,required=True);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();start,end=a.frame_range
motion=dict(np.load(src/'g1_motion.npz'));obj=np.load(src/'object_motion.npz');q=motion['qpos'].copy()
assert 0<=min(start,end)<=max(start,end)<len(q)
settings=json.loads((src/'manual_path_edits.json').read_text())
assert settings['contact_frame']<=min(start,end) and max(start,end)<settings['release_start']
m=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));m.opt.disableflags=0;d=mujoco.MjData(m)
body=lambda n:mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n)
feet=[body(s+'_ankle_roll_link') for s in ['left','right']];oid=body('demo_object');pelvis=body('pelvis')
robot=[belongs(m,int(b),pelvis) for b in m.geom_bodyid]
legs=[j for j in range(1,m.njnt) if any(s in (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) or '') for s in ['_hip_','_knee_','_ankle_'])]
assert len(legs)==12
adr=m.jnt_qposadr[legs];lower=m.jnt_range[legs,0];upper=m.jnt_range[legs,1]
rot=lambda wxyz:Rotation.from_quat(np.roll(wxyz,-1))
def place(f):
    d.mocap_pos[0]=obj['position'][f];d.mocap_quat[0]=obj['quaternion_wxyz'][f];kin(m,d)
d.qpos[:]=q[start];place(start);footpos=d.xpos[feet].copy();footrot=d.xmat[feet].reshape(2,3,3).copy()
rootlocal=rot(obj['quaternion_wxyz'][start]).inv().apply(q[start,:3]-obj['position'][start])
rootrelative=rot(obj['quaternion_wxyz'][start]).inv()*rot(q[start,3:7])
rows=[];previous=start
for f in range(start,end+(1 if end>=start else -1),1 if end>=start else -1):
    d.qpos[:]=q[start];R=rot(obj['quaternion_wxyz'][f]);d.qpos[:3]=R.apply(rootlocal)+obj['position'][f]
    d.qpos[3:7]=np.roll((R*rootrelative).as_quat(),1);d.qpos[adr]=q[previous,adr];place(f)
    def residual(x):
        d.qpos[adr]=x;kin(m,d)
        return np.concatenate([(d.xpos[feet]-footpos).ravel()]+[Rotation.from_matrix(footrot[k]@d.xmat[b].reshape(3,3).T).as_rotvec()*.2 for k,b in enumerate(feet)])
    fit=least_squares(residual,np.clip(d.qpos[adr],lower,upper),bounds=(lower,upper),xtol=1e-12,gtol=1e-12,ftol=1e-12,max_nfev=300)
    residual(fit.x);q[f]=d.qpos
    depth=max([0.]+[-float(c.dist) for c in stable_contacts(m,d) if robot[c.geom1] or robot[c.geom2]])
    row=dict(frame=f,foot_position_drift_m=float(np.linalg.norm(d.xpos[feet]-footpos,axis=1).max()),max_penetration_m=depth,gravity_feasible=gravity_supported(m,d,oid),max_joint_step_rad=float(abs(q[f,7:]-q[previous,7:]).max()))
    rows.append(row);print(json.dumps(row),flush=True);previous=f
dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','object_motion.npz','hand_model.json','manual_path_edits.json','object_scene_audit.json','bimanual_grasp_candidate.json']:
    if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True)
shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
motion.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:]);motion.pop('body_positions',None)
np.savez(dst/'g1_motion.npz',**motion)
(dst/'transport_candidate.json').write_text(json.dumps(dict(source=str(src),frame_range=[start,end],rows=rows,candidate_only=True,independent_audits_required=True),indent=2))
