"""Apply one bounded finger adjustment consistently across a short segment.

Checks the same 120-Hz interpolation and every held frame's static gravity
support. Only candidates already within one micrometer are eligible.
"""
import argparse,json,shutil
from pathlib import Path
import mujoco,numpy as np
from fit_demo_dreamcontrol_hands import kin,belongs
from demo_box_separation import stable_contacts
from demo_grasp_contacts import gravity_supported
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame-range',type=int,nargs=2,required=True);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();first,last=a.frame_range
motion=dict(np.load(src/'g1_motion.npz'));obj=np.load(src/'object_motion.npz');original=motion['qpos'].copy()
assert 0<=first<last<len(original)
m=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));m.opt.disableflags=0;d=mujoco.MjData(m);vel=np.zeros(m.nv)
oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object');pelvis=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'pelvis');robot=[belongs(m,int(b),pelvis) for b in m.geom_bodyid]
def set_pose(q,f,fraction=0):
    d.qpos[:]=q[f];d.mocap_pos[0]=obj['position'][f];d.mocap_quat[0]=obj['quaternion_wxyz'][f]
    if fraction:
        mujoco.mj_differentiatePos(m,vel,1.,q[f],q[f+1]);mujoco.mj_integratePos(m,d.qpos,vel,fraction)
        d.mocap_pos[0]=(1-fraction)*obj['position'][f]+fraction*obj['position'][f+1]
        a0=obj['quaternion_wxyz'][f];b=obj['quaternion_wxyz'][f+1];b=b if a0@b>=0 else -b
        d.mocap_quat[0]=(1-fraction)*a0+fraction*b;d.mocap_quat[0]/=np.linalg.norm(d.mocap_quat[0])
    kin(m,d)
def depth(q):
    worst=0.
    for f in range(first,last+1):
        for fraction in ([0,.25,.5,.75] if f<last else [0]):
            set_pose(q,f,fraction)
            worst=max(worst,max([0.]+[-float(c.dist) for c in stable_contacts(m,d) if robot[c.geom1] or robot[c.geom2] or oid in [m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]]]))
    return worst
before=depth(original)
assert before<=1e-6,'Only sub-micrometer repairs are permitted'
selected=None
for magnitude in [1e-6,3e-6,1e-5,3e-5,1e-4]:
    for joint in list(range(23,30))+list(range(37,44)):
        for sign in [-1,1]:
            q=original.copy();adr=m.jnt_qposadr[joint];q[first:last+1,adr]+=sign*magnitude
            if np.any(q[first:last+1,adr]<m.jnt_range[joint,0]) or np.any(q[first:last+1,adr]>m.jnt_range[joint,1]):continue
            after=depth(q)
            if after>1e-8:continue
            supported=True
            for f in range(first,last+1):
                set_pose(q,f)
                if not gravity_supported(m,d,oid):supported=False;break
            if supported:selected=(q,joint,sign*magnitude,after);break
        if selected:break
    if selected:break
if selected is None:raise RuntimeError('No bounded segment adjustment passed geometry and gravity')
q,joint,change,after=selected;dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','object_motion.npz','hand_model.json','manual_path_edits.json','object_scene_audit.json']:
    if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True);shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
motion.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:]);motion.pop('body_positions',None);np.savez(dst/'g1_motion.npz',**motion)
set_pose(q,last);grasp={};R=d.xmat[oid].reshape(3,3)
for side,start in [('left',23),('right',37)]:
    wrist=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,side+'_wrist_yaw_link')
    grasp[side]=dict(wrist_position_in_object=(R.T@(d.xpos[wrist]-d.xpos[oid])).tolist(),wrist_rotation_in_object=(R.T@d.xmat[wrist].reshape(3,3)).tolist(),finger_qpos=q[last,m.jnt_qposadr[list(range(start,start+7))]].tolist())
(dst/'bimanual_grasp_candidate.json').write_text(json.dumps(grasp,indent=2));settings=json.loads((dst/'manual_path_edits.json').read_text());settings['bimanual_grasp_candidate']=str(dst/'bimanual_grasp_candidate.json');(dst/'manual_path_edits.json').write_text(json.dumps(settings,indent=2))
report=dict(source=str(src),frame_range=[first,last],joint=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,joint),change_rad=change,before_penetration_m=before,after_penetration_m=after,gravity_feasible=True,candidate_only=True,independent_audit_required=True)
(dst/'segment_polish.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
