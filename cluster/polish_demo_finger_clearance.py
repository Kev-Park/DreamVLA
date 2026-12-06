"""Small finger-only clearance correction around independently audited contacts.

Body, wrist, object trajectories and collision geometry remain unchanged.
The resulting candidate requires the full independent interpolation audit.
"""
import argparse,json,shutil
from pathlib import Path
import mujoco,numpy as np
from scipy.optimize import minimize
from fit_demo_dreamcontrol_hands import kin,write

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
audit=json.loads((a.source/'dense_collision_audit.json').read_text())
bad=[v['frame'] for v in audit['worst_pairs'].values() if v['depth_m']>0]
if not bad:raise ValueError('No audited intersections to correct')
a.destination.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','object_motion.npz','hand_model.json','manual_path_edits.json']:
    if (a.source/name).exists():shutil.copy2(a.source/name,a.destination/name)
(a.destination/'environment').symlink_to((a.source/'environment').resolve(),target_is_directory=True)
shutil.copy2(a.source.parent/'shared_scene.json',a.destination.parent/'shared_scene.json')
m=mujoco.MjModel.from_xml_path(str(a.destination/'scene.xml'));m.opt.disableflags=0;m.geom_margin[:]=.002;m.pair_margin[:]=.002
d=mujoco.MjData(m);motion=dict(np.load(a.source/'g1_motion.npz'));q=motion['qpos'].copy();obj=np.load(a.source/'object_motion.npz')
joints=[j for j in range(1,m.njnt) if (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) or '').startswith('right_hand_')]
if len(joints)!=7:raise ValueError(f'Expected DreamControl right hand, got {len(joints)} joints')
qa=m.jnt_qposadr[joints];va=m.jnt_dofadr[joints];first=max(1,int(np.floor(min(bad)))-3);last=min(len(q)-2,int(np.ceil(max(bad)))+4);n=last-first+1;k=len(joints)
original=q[first:last+1,qa].copy();base=q[:,qa].copy();j1=np.zeros((3,m.nv));j2=j1.copy();vel=np.zeros(m.nv);calls=0
def objective(flat):
    global calls
    x=flat.reshape(n,k);delta=x-original;cost=10*float(np.sum(delta*delta));grad=20*delta
    all_fingers=base.copy();all_fingers[first:last+1]=x
    # Preserve the existing articulated-hand speed bound.
    diff=np.diff(all_fingers,axis=0);excess=np.maximum(abs(diff)-np.deg2rad(6),0)
    cost+=1e7*float(np.sum(excess*excess));g=2e7*excess*np.sign(diff);whole=np.zeros_like(all_fingers);whole[:-1]-=g;whole[1:]+=g;grad+=whole[first:last+1]
    worst=0.
    for f in range(first-1,last+1):
        for fraction in [0.,.25,.5,.75]:
            d.qpos[:]=q[f];mujoco.mj_differentiatePos(m,vel,1.,q[f],q[f+1]);mujoco.mj_integratePos(m,d.qpos,vel,fraction)
            d.qpos[qa]=(1-fraction)*all_fingers[f]+fraction*all_fingers[f+1]
            d.mocap_pos[0]=(1-fraction)*obj['position'][f]+fraction*obj['position'][f+1]
            a0=obj['quaternion_wxyz'][f];a1=obj['quaternion_wxyz'][f+1];a1=a1 if a0@a1>=0 else -a1
            d.mocap_quat[0]=(1-fraction)*a0+fraction*a1;d.mocap_quat[0]/=np.linalg.norm(d.mocap_quat[0]);kin(m,d)
            for c in d.contact:
                gap=.0003-float(c.dist)
                if gap<=0:continue
                b1,b2=map(int,m.geom_bodyid[[c.geom1,c.geom2]])
                mujoco.mj_jac(m,d,j1,None,c.pos,b1);mujoco.mj_jac(m,d,j2,None,c.pos,b2)
                derivative=np.array(c.frame[:3])@(j2-j1)[:,va]
                if np.linalg.norm(derivative)<1e-12:continue
                worst=max(worst,-float(c.dist));cost+=1e8*gap*gap;local=-2e8*gap*derivative
                for frame,weight in [(f,1-fraction),(f+1,fraction)]:
                    if first<=frame<=last:grad[frame-first]+=weight*local
    calls+=1
    if calls%10==0:print(json.dumps(dict(calls=calls,cost=cost,max_penetration_m=worst)),flush=True)
    return cost,grad.ravel()
bounds=[tuple(m.jnt_range[j]) for _ in range(n) for j in joints]
result=minimize(objective,original.ravel(),jac=True,bounds=bounds,method='L-BFGS-B',options=dict(maxiter=200,maxls=30,ftol=1e-12,gtol=1e-8))
q[first:last+1,qa]=result.x.reshape(n,k);positions=[]
for f,pose in enumerate(q):
    d.qpos[:]=pose;d.mocap_pos[0]=obj['position'][f];d.mocap_quat[0]=obj['quaternion_wxyz'][f];kin(m,d);positions.append(d.xpos.copy())
motion.update(qpos=q,joint_positions=q[:,7:],body_positions=np.array(positions));np.savez(a.destination/'g1_motion.npz',**motion)
write(a.destination/'finger_polish_receipt.json',dict(source=str(a.source),frames=[first,last],joint_names=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) for j in joints],max_change_deg=float(np.rad2deg(abs(result.x.reshape(n,k)-original)).max()),optimizer_success=bool(result.success),optimizer_message=str(result.message),full_motion_validated=False,body_wrist_and_object_unchanged=True))
print('FINGER_POLISH_CANDIDATE',flush=True)
