"""Load the existing reconstruction scene and export its native collision hulls."""
import argparse,os,json,hashlib,traceback
from pathlib import Path
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
for key in ['assets','output']:p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--native-contact-record',type=Path,help='Freeze an attributed recorded state and independently ray-query its deepest contact')
AppLauncher.add_app_launcher_args(p);a=p.parse_args();os.environ['HS_RECONSTRUCTION_ASSETS']=str(a.assets.resolve());launcher=AppLauncher(a);app=launcher.app;env=None;exit_code=0
try:
    import gymnasium as gym,isaaclab_tasks
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from vla_sonic.physics_overrides import apply_sonic_physics_overrides,apply_hand_gain_override
    from vla_sonic.robot_29dof import apply_29dof_waist_override
    from native_collision_export import export_native_hand_hulls
    cfg=parse_env_cfg('Isaac-Motion-Tracking-Reconstruction-v0',device=a.device,num_envs=48);cfg.seed=0
    if a.native_contact_record:
        from isaaclab.sensors import ContactSensorCfg
        source=json.loads((a.native_contact_record.parent/'report.json').read_text());parts=source['object_contact_filter_bodies'];cfg.sim.enable_scene_query_support=True
        cfg.scene.object.spawn.activate_contact_sensors=True
        cfg.scene.contact_query=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Object',update_period=0.,history_length=1,track_contact_points=True,max_contact_data_count_per_prim=512,filter_prim_paths_expr=['{ENV_REGEX_NS}/Robot/'+name for name in parts])
    apply_sonic_physics_overrides(cfg);apply_hand_gain_override(cfg);apply_29dof_waist_override(cfg)
    a.output.mkdir(parents=True,exist_ok=False);env=gym.make('Isaac-Motion-Tracking-Reconstruction-v0',cfg=cfg).unwrapped;env.reset()
    result=export_native_hand_hulls(env,a.output)
    assert result['complete'],'Native collision export is incomplete; inspect its per-mesh errors. No proxy may be used.'
    if a.native_contact_record:
        import numpy as np,torch
        from omni.physx import get_physx_scene_query_interface
        source=json.loads((a.native_contact_record.parent/'report.json').read_text());case=next(c for c in source['acquisition_cases'] if c['data']==a.native_contact_record.name)
        assert hashlib.sha256(a.native_contact_record.read_bytes()).hexdigest()==case['data_sha256']
        with np.load(a.native_contact_record) as z:data={k:z[k].copy() for k in z.files}
        frame,column=np.unravel_index(np.maximum(0.,-data['native_contact_min_separation']).argmax(),data['native_contact_min_separation'].shape);eid=case['env_id'];part=source['object_contact_filter_bodies'][column]
        assert env.motion_lib.manifest['clips'][int(env.motion_ids[eid])]['clip']==case['clip']
        robot,obj=env.scene['robot'],env.scene['object'];ids=torch.tensor([eid],device=env.device);joint_ids=[robot.joint_names.index(n) for n in data['joint_names'].tolist()];q=data['qpos'][frame];origin=env.scene.env_origins[eid]
        rp=torch.tensor(q[:7],device=env.device,dtype=torch.float32)[None];rp[:,:3]+=origin;op=torch.tensor(data['object_pose_wxyz'][frame],device=env.device,dtype=torch.float32)[None];op[:,:3]+=origin
        robot.write_root_pose_to_sim(rp,env_ids=ids);robot.write_root_velocity_to_sim(torch.zeros((1,6),device=env.device),env_ids=ids);pos=torch.tensor(q[7:],device=env.device,dtype=torch.float32)[None];robot.write_joint_state_to_sim(pos,torch.zeros_like(pos),joint_ids=joint_ids,env_ids=ids);obj.write_root_pose_to_sim(op,env_ids=ids);obj.write_root_velocity_to_sim(torch.zeros((1,6),device=env.device),env_ids=ids)
        env.sim.physics_sim_view.update_articulations_kinematic();env.sim.forward();env.scene.update(dt=env.physics_dt)
        joint_error=float(abs(robot.root_physx_view.get_dof_positions()[eid,joint_ids]-pos[0]).max())
        link_index=robot.body_names.index(part);link_position=robot.root_physx_view.get_link_transforms()[eid,link_index,:3].cpu().numpy()-origin.cpu().numpy();link_error=float(np.linalg.norm(link_position-data['native_link_position'][frame,link_index]))
        assert joint_error<1e-5 and link_error<1e-4,('Frozen native state mismatch',joint_error,link_error)
        # The GPU scene-query broadphase is populated by a simulation step.
        # Keep this diagnostic distinct from the exact frozen input state.
        robot.set_joint_position_target(pos,joint_ids=joint_ids,env_ids=ids);env.scene.write_data_to_sim();env.sim.physics_sim_view.update_articulations_kinematic();env.sim.step(render=False);env.scene.update(dt=env.physics_dt)
        from native_grasp_search import deepest_contact_witnesses
        sensor=env.scene['contact_query'];_=sensor.data;_,cp,cn,cs,cc,ci=sensor.contact_physx_view.get_contact_data(dt=env.physics_dt);minimum,_,_,_=deepest_contact_witnesses(cs,cp,cn,cc,ci);minimum=sensor._view_rows(minimum,len(parts)).reshape(env.num_envs,len(parts));post_sdk=float(minimum[eid,column])
        post_q=np.r_[robot.data.root_pos_w[eid].cpu().numpy()-origin.cpu().numpy(),robot.data.root_quat_w[eid].cpu().numpy(),robot.data.joint_pos[eid,joint_ids].cpu().numpy()];post_obj=np.r_[obj.data.root_pos_w[eid].cpu().numpy()-origin.cpu().numpy(),obj.data.root_quat_w[eid].cpu().numpy()];np.savez(a.output/'contact_query_post_state.npz',qpos=post_q,object_pose_wxyz=post_obj,joint_names=data['joint_names'])
        point=data['native_contact_point_world'][frame,column]+origin.cpu().numpy();normal=data['native_contact_normal_world'][frame,column];normal/=np.linalg.norm(normal);rays=[]
        for sign in [1.,-1.]:
            hits=[]
            def collect(hit):
                def v(k):return hit[k] if isinstance(hit,dict) else getattr(hit,k)
                hits.append(dict(body=str(v('rigidBody')),collision=str(v('collision')),position_world=[float(x) for x in v('position')],distance_m=float(v('distance'))));return True
            get_physx_scene_query_interface().raycast_all(tuple(point-sign*.15*normal),tuple(sign*normal),.3,collect,True)
            rays.append(dict(direction_sign=sign,hits=hits))
        hand=next((h for h in rays[0]['hits'] if h['body'].endswith('/'+part)),None);object_path=obj.root_physx_view.prim_paths[eid];object_hit=next((h for h in rays[1]['hits'] if h['body']==object_path),None)
        gap=float(normal@(np.array(hand['position_world'])-object_hit['position_world'])) if hand and object_hit else None
        proof=dict(complete=True,training_gate_passed=False,scope='One-step diagnostic from an exactly verified recorded input state; post-step native rays and SDK data, not a trajectory qualification',source_state_sha256=case['data_sha256'],frame=int(frame),source_time_s=float(data['time'][frame]),part=part,frozen_joint_error_rad=joint_error,frozen_link_error_m=link_error,post_joint_change_rad=float(abs(post_q[7:]-q[7:]).max()),post_object_translation_m=float(np.linalg.norm(post_obj[:3]-data['object_pose_wxyz'][frame,:3])),recorded_sdk_separation_m=float(data['native_contact_min_separation'][frame,column]),post_sdk_separation_m=post_sdk,native_ray_surface_gap_m=gap,rays=rays)
        (a.output/'frozen_native_contact_query.json').write_text(json.dumps(proof,indent=2));print('FROZEN_NATIVE_QUERY',proof['recorded_sdk_separation_m'],gap,flush=True)
except BaseException:
    exit_code=1;a.output.mkdir(parents=True,exist_ok=True);error=traceback.format_exc();(a.output/'error.json').write_text(json.dumps(dict(complete=False,error=error),indent=2));print(error,flush=True)
finally:
    if env is not None:env.close()
    app.close(wait_for_replicator=False,exit_code=exit_code)
