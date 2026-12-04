"""Whole-sequence collision repair with unmodified collision geometry.

Optimize body/hand hinge positions, root translation and object translation.
Retain root/object orientations and observed task targets. Every candidate is
saved separately and audited; passing geometry does not certify a dynamic grasp.
"""
import argparse,json,shutil,time
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d
from fit_demo_dreamcontrol_hands import kin,belongs,write
BASE=Path.home()/'kevin/eval_videos'

def run(clip,revision,iterations,source_root=None):
    source=BASE/f'demo_reconstruction_v12_dreamcontrol_continuous/clip{clip:02d}'
    if revision>1:source=BASE/f'demo_reconstruction_v12_clearance_r{revision-1}/clip{clip:02d}'
    if source_root is not None:source=source_root/f'clip{clip:02d}'
    out=BASE/f'demo_reconstruction_v12_clearance_r{revision}';dst=out/source.name
    dst.mkdir(parents=True,exist_ok=False)
    for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json']:
        shutil.copy2(source/name,dst/name)
    (dst/'environment').symlink_to((source/'environment').resolve(),target_is_directory=True)
    shutil.copy2(BASE/'demo_reconstruction_v12_review2/shared_scene.json',out/'shared_scene.json')
    m=mujoco.MjModel.from_xml_path(str(dst/'scene.xml'));m.opt.disableflags=0
    # Generate near contacts before penetration so the clearance loss is
    # continuous as pairs enter/leave the narrow phase. Shapes stay unchanged.
    m.geom_margin[:]=.005;m.pair_margin[:]=.005
    d=mujoco.MjData(m)
    motion=dict(np.load(dst/'g1_motion.npz'));obj=dict(np.load(dst/'object_motion.npz'));q=motion['qpos'].copy();n=len(q)
    pelvis=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'pelvis');oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object')
    robot=np.array([belongs(m,int(b),pelvis) for b in m.geom_bodyid]);feet=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,s+'_ankle_roll_link') for s in ['left','right']]
    wrists=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,s+'_wrist_yaw_link') for s in ['left','right']]
    # Fixed quaternion means selected Jacobian columns are exact derivatives
    # of absolute translations/hinge coordinates used by scipy.
    qi=np.r_[np.arange(3),np.arange(7,m.nq)];vi=np.r_[np.arange(3),np.arange(6,m.nv)];dim=len(qi)+3
    x0=np.c_[q[:,qi],obj['position']];x=x0.copy();j1=np.zeros((3,m.nv));j2=j1.copy()
    foot_targets=[];wrist_targets=[]
    for f in range(n):
        d.qpos[:]=q[f];kin(m,d);foot_targets.append(d.xpos[feet].copy());wrist_targets.append(d.xpos[wrists].copy())
    foot_targets=np.array(foot_targets);wrist_targets=np.array(wrist_targets)
    bounds=[]
    for f in range(n):
        bounds.extend([(v,v) for v in x0[f,:3]])
        bounds.extend([(q[f,m.jnt_qposadr[j]],q[f,m.jnt_qposadr[j]]) if j<=12 else tuple(m.jnt_range[j]) if m.jnt_limited[j] else (None,None) for j in range(1,m.njnt)])
        bounds.extend([(v-.25,v+.25) for v in x0[f,-3:]])
    weights=np.r_[np.full(3,20.),np.full(m.nq-7,.01),np.full(3,20.)]
    shutil.copy2(__file__,dst/'repair_source.py')
    if (source/'manual_path_edits.json').exists():shutil.copy2(source/'manual_path_edits.json',dst/'manual_path_edits.json')
    # Smoothness is evaluated across the whole sequence, not clipped greedily.
    speed_weight=np.r_[np.full(3,300.),np.full(m.nq-7,5.),np.full(3,300.)]
    accel_weight=speed_weight*10
    calls=0;start=time.monotonic();last={}
    def objective(flat):
        nonlocal calls,last
        a=flat.reshape(n,dim);grad=2*(a-x0)*weights;cost=float(np.sum((a-x0)**2*weights))
        diff=np.diff(a,axis=0);cost+=float(np.sum(diff**2*speed_weight));v=2*diff*speed_weight;grad[:-1]-=v;grad[1:]+=v
        limit=np.r_[np.full(3,.015),np.full(m.nq-7,np.deg2rad(3)),np.full(3,.015)]
        excess=np.maximum(abs(diff)-limit,0);cost+=float(1e5*np.sum(excess**2));v=2e5*excess*np.sign(diff);grad[:-1]-=v;grad[1:]+=v
        acc=np.diff(a,n=2,axis=0);cost+=float(np.sum(acc**2*accel_weight));v=2*acc*accel_weight;grad[:-2]+=v;grad[1:-1]-=2*v;grad[2:]+=v
        worst=0.;violations=0
        for f in range(n):
            for fraction in ([0,.5] if f<n-1 else [0]):
                state=a[f] if not fraction else (a[f]+a[f+1])*.5
                d.qpos[:]=q[f]
                if fraction:
                    velocity=np.zeros(m.nv);mujoco.mj_differentiatePos(m,velocity,1.,q[f],q[f+1]);mujoco.mj_integratePos(m,d.qpos,velocity,fraction)
                d.qpos[qi]=state[:-3];d.mocap_pos[0]=state[-3:]
                qa=obj['quaternion_wxyz'][f];qb=obj['quaternion_wxyz'][min(f+1,n-1)];qb=qb if qa@qb>=0 else -qb
                d.mocap_quat[0]=(1-fraction)*qa+fraction*qb;d.mocap_quat[0]/=np.linalg.norm(d.mocap_quat[0]);kin(m,d)
                localgrad=np.zeros(dim)
                for b,target in zip(feet,(1-fraction)*foot_targets[f]+fraction*foot_targets[min(f+1,n-1)]):
                    error=d.xpos[b]-target;mujoco.mj_jac(m,d,j1,None,d.xpos[b],b)
                    cost+=1000*float(error@error);localgrad[:-3]+=2000*error@j1[:,vi]
                for b,target in zip(wrists,(1-fraction)*wrist_targets[f]+fraction*wrist_targets[min(f+1,n-1)]):
                    error=d.xpos[b]-target;mujoco.mj_jac(m,d,j1,None,d.xpos[b],b)
                    cost+=2*float(error@error);localgrad[:-3]+=4*error@j1[:,vi]
                for c in d.contact:
                    b1=int(m.geom_bodyid[c.geom1]);b2=int(m.geom_bodyid[c.geom2])
                    if not(robot[c.geom1] or robot[c.geom2] or b1==oid or b2==oid):continue
                    depth=.001-float(c.dist)
                    if depth<=0:continue
                    worst=max(worst,-float(c.dist));violations+=int(c.dist<-.0001)
                    mujoco.mj_jac(m,d,j1,None,c.pos,b1);mujoco.mj_jac(m,d,j2,None,c.pos,b2)
                    normal=np.array(c.frame[:3]);g=np.r_[normal@(j2-j1)[:,vi],normal*((b2==oid)-(b1==oid))]
                    cost+=1e6*depth*depth;localgrad-=2e6*depth*g
                grad[f]+=(1-fraction)*localgrad
                if fraction:grad[f+1]+=fraction*localgrad
        calls+=1;last=dict(calls=calls,cost=cost,max_penetration_m=worst,contacts_over_01mm=violations,elapsed_s=time.monotonic()-start)
        if calls%10==0:print(json.dumps(last),flush=True)
        return cost,grad.ravel()
    res=minimize(objective,x.ravel(),jac=True,bounds=bounds,method='L-BFGS-B',options=dict(maxiter=iterations,ftol=1e-12,gtol=1e-6,maxls=40,maxcor=20))
    x=res.x.reshape(n,dim);q[:,qi]=x[:,:-3];obj['position']=x[:,-3:];positions=[];frames=[];pairs={};foot_errors=[]
    for f in range(n):
        d.qpos[:]=q[f];d.mocap_pos[0]=obj['position'][f];d.mocap_quat[0]=obj['quaternion_wxyz'][f];kin(m,d);positions.append(d.xpos.copy());depths=[]
        foot_errors.append(float(np.max(np.linalg.norm(d.xpos[feet]-foot_targets[f],axis=1))))
        for c in d.contact:
            b1=int(m.geom_bodyid[c.geom1]);b2=int(m.geom_bodyid[c.geom2])
            if not(robot[c.geom1] or robot[c.geom2] or b1==oid or b2==oid):continue
            depths.append(max(0.,-float(c.dist)))
            if c.dist<0:
                key=' / '.join(mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,b) or 'world' for b in [b1,b2])
                if -c.dist>pairs.get(key,{}).get('depth_m',0):pairs[key]=dict(depth_m=-float(c.dist),frame=f)
        frames.append(dict(frame=f,max_penetration_m=max(depths,default=0)))
    motion.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:],body_positions=np.array(positions))
    np.savez(dst/'g1_motion.npz',**motion);np.savez(dst/'object_motion.npz',**obj)
    report=dict(complete=True,source=str(source),solver_success=bool(res.success),solver_message=str(res.message),iterations=int(res.nit),evaluations=calls,frames=frames,max_penetration_m=max(f['max_penetration_m'] for f in frames),max_joint_step_deg=float(np.rad2deg(abs(np.diff(q[:,7:],axis=0))).max()),max_foot_displacement_m=max(foot_errors),worst_pairs=pairs,physical_grasp_validated=False,collision_geometry_modified=False)
    write(dst/'clearance_audit.json',report);print('COMPLETE',json.dumps({k:v for k,v in report.items() if k not in ['frames','worst_pairs']}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--clip',required=True,type=int);p.add_argument('--revision',type=int,default=1);p.add_argument('--iterations',type=int,default=400);p.add_argument('--source-root',type=Path);a=p.parse_args();run(a.clip,a.revision,a.iterations,a.source_root)
