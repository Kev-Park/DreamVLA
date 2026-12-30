"""Validate actuator-aware joint targets in the isolated fixture, never a policy."""
from pathlib import Path
import json,hashlib
import numpy as np
import torch


def validate(env,robot,obj,body,fingers,hold_times,support_pose,report,output,source):
    from vla_sonic.digit_control import FINGER_NAMES
    source=Path(source);proposal=json.loads(source.read_text());assert proposal['complete'];output=Path(output)
    n=env.num_envs;assert n==48;dt=env.physics_dt;assignment=env.motion_ids.cpu().numpy();groups=[np.flatnonzero(assignment==i) for i in range(6)]
    initial=env.motion_lib.get_motion_state(env.motion_ids,hold_times)
    fixed_root=torch.cat([initial['root_pos']+env.scene.env_origins,initial['root_rot']],dim=-1)
    joints=torch.cat([initial['dof_pos'],initial['finger_pos']],dim=-1);allidx=torch.cat([body,fingers])
    targets=initial['finger_pos'].clone();scales=[0.,.5,.75,1.,1.25,1.5,2.,-1.]
    direct=proposal.get('validation_cases')
    for clip,ids in enumerate(groups):
        if direct:
            assert direct[clip]['clip']==env.motion_lib.manifest['clips'][clip]['clip']
            for eid,case in zip(ids,direct[clip]['cases']):targets[eid]=torch.as_tensor(case['command_targets'],device=env.device,dtype=targets.dtype)
            continue
        item=proposal['clips'][clip];assert item['clip']==env.motion_lib.manifest['clips'][clip]['clip']
        if not item['independent']['feasible']:continue
        displacement=torch.as_tensor(item['independent']['command_targets'],device=env.device,dtype=targets.dtype)-initial['finger_pos'][ids[0]]
        for eid,scale in zip(ids,scales):targets[eid]+=scale*displacement
    targets=torch.maximum(torch.minimum(targets,robot.data.soft_joint_pos_limits[:,fingers,1]),robot.data.soft_joint_pos_limits[:,fingers,0])
    env.reset();robot.write_root_pose_to_sim(fixed_root);robot.write_root_velocity_to_sim(torch.zeros((n,6),device=env.device));robot.write_joint_state_to_sim(joints,torch.zeros_like(joints),joint_ids=allidx)
    object_pose=initial['object_poses'].clone();object_pose[:,:3]+=env.scene.env_origins;obj.write_root_pose_to_sim(object_pose);obj.write_root_velocity_to_sim(torch.zeros((n,6),device=env.device))
    support=env.scene['grip_support'];support.write_root_pose_to_sim(support_pose);support.write_root_velocity_to_sim(torch.zeros((n,6),device=env.device));env.sim.forward();env.scene.update(dt=dt)
    report.update(search_algorithm='One native batch of eight scales of independent-joint torque-derived preload per clip. Diagnostic proposal only.',force_prior_path=str(source),force_prior_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),search_history=[],cases=[],baseline_cases=[],search_complete=False,
        hold_preload=dict(duration_s=.7,method='Physical support for acquisition, then free object. No object state overwrite after initial placement.'),
        production_changed=False,limitations=report['limitations']+['Independent-joint target proposals are not the production six-command residual interface.'])
    frames=[];withdrawn=False
    for step in range(int(round(2.7/dt))+1):
        stamp=step*dt-.7
        if stamp>=-dt/2 and not withdrawn:
            away=support_pose.clone();away[:,2]-=2;support.write_root_pose_to_sim(away);withdrawn=True
        if step%4==0:frames.append(dict(time=stamp,qpos=torch.cat([robot.data.root_pos_w-env.scene.env_origins,robot.data.root_quat_w,robot.data.joint_pos[:,allidx]],dim=-1).cpu().numpy(),object_pose_wxyz=torch.cat([obj.data.root_pos_w-env.scene.env_origins,obj.data.root_quat_w],dim=-1).cpu().numpy(),finger_torque=robot.data.applied_torque[:,fingers].cpu().numpy()))
        if step==int(round(2.7/dt)):break
        robot.write_root_pose_to_sim(fixed_root);robot.write_root_velocity_to_sim(torch.zeros((n,6),device=env.device));robot.write_joint_state_to_sim(initial['dof_pos'],torch.zeros_like(initial['dof_pos']),joint_ids=body)
        robot.set_joint_position_target(initial['dof_pos'],joint_ids=body);robot.set_joint_position_target(targets,joint_ids=fingers);env.scene.write_data_to_sim()
        env.sim.physics_sim_view.update_articulations_kinematic();report['articulation_kinematics_flushed_before_step']=True
        env.sim.step(render=False);env.scene.update(dt=dt)
    times=np.array([f['time'] for f in frames]);poses=np.stack([f['object_pose_wxyz'] for f in frames]);Q=np.stack([f['qpos'] for f in frames]);torques=np.stack([f['finger_torque'] for f in frames]);free=times>=.2;expected=initial['object_poses'].cpu().numpy();error=np.linalg.norm(poses[:,:,:3]-expected[None,:,:3],axis=-1);angles=2*np.arccos(np.clip(abs((poses[:,:,3:]*expected[None,:,3:]).sum(-1)),0,1));drop=np.maximum(0.,expected[:,2]-poses[free,:,2].min(0));score=error[free].mean(0)+2*drop+.03*angles[free].mean(0)
    for clip,ids in enumerate(groups):
        name=env.motion_lib.manifest['clips'][clip]['clip']
        for k,(eid,scale) in enumerate(zip(ids,scales)):report['search_history'].append(dict(clip=name,env_id=int(eid),parameter=direct[clip]['cases'][k]['parameter'] if direct else scale,parameter_name=direct[clip]['cases'][k]['parameter_name'] if direct else 'torque_scale',cost=float(score[eid]),maximum_object_drop_m=float(drop[eid]),mean_object_error_m=float(error[free,eid].mean()),retained_fraction=float(((error[free,eid]<.015)&(angles[free,eid]<.25)).mean())))
        for label,eid in [('baseline',int(ids[0])),('best',int(ids[np.argmin(score[ids])]))]:
            row=next(dict(v) for v in report['search_history'] if v['env_id']==eid);path=output/f'{name}_{label}.npz';np.savez(path,time=times,qpos=Q[:,eid],object_pose_wxyz=poses[:,eid],finger_torque=torques[:,eid],finger_target=targets[eid].cpu().numpy(),joint_names=np.array(list(env.motion_lib.joint_names)+list(FINGER_NAMES)))
            row.update(data=path.name,data_sha256=hashlib.sha256(path.read_bytes()).hexdigest());report['baseline_cases' if label=='baseline' else 'cases'].append(row)
        print('NATIVE_FORCE_PRIOR',name,'drop_mm',round(report['cases'][-1]['maximum_object_drop_m']*1000,3),'retained',report['cases'][-1]['retained_fraction'],flush=True)
    report['search_complete']=True
    (output/'report.json').write_text(json.dumps(report,indent=2))
