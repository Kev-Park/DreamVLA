"""Policy-free grasp isolation: prescribed body, dynamic fingers and free object.

The externally prescribed body supplies unmeasured forces. This diagnostic can
isolate finger actuation/contact failure; it cannot establish free-body robot
execution or trained-policy task success. No production settings are changed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--assets',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--protocol',choices=['moving','hold'],default='moving')
p.add_argument('--search',action='store_true',help='Diagnostic-only native per-digit/opposition search; never changes a policy or production controller')
AppLauncher.add_app_launcher_args(p)
a=p.parse_args();os.environ['HS_RECONSTRUCTION_ASSETS']=str(a.assets.resolve())
if a.search and a.protocol!='hold':p.error('Search requires the isolated hold protocol')
nenv=48 if a.search else 6
launcher=AppLauncher(a);app=launcher.app;env=None
a.output.mkdir(parents=True,exist_ok=False)
r=dict(complete=False,started=time.time(),cases=[],success_assessed=False,
    assets_path=str(a.assets.resolve()),assets_sha256=hashlib.sha256(a.assets.read_bytes()).hexdigest(),
    purpose=__doc__,protocol=a.protocol,closure_biases_rad=[0.,.05,.10,.20],
    limitations=['Root and 29 body joints are externally prescribed at each physics step.',
                 'Finger net contact forces include the room and other bodies, not object-only forces.',
                 'A failed fixture requires debugging before inferring synthesis or policy limitations.'])
def save():(a.output/'report.json').write_text(json.dumps(r,indent=2,allow_nan=False))
save()
try:
 import torch,numpy as np,gymnasium as gym,isaaclab_tasks
 from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
 from vla_sonic.physics_overrides import apply_sonic_physics_overrides,apply_hand_gain_override
 from vla_sonic.robot_29dof import apply_29dof_waist_override
 from vla_sonic.digit_control import FINGER_NAMES,closure_residual_targets
 import isaaclab.utils.math as math_utils
 cfg=parse_env_cfg('Isaac-Motion-Tracking-Reconstruction-v0',device=a.device,num_envs=nenv)
 cfg.seed=0;apply_sonic_physics_overrides(cfg);apply_hand_gain_override(cfg);apply_29dof_waist_override(cfg)
 diagnostic_document=json.loads(a.assets.read_text())
 prescribed_body=diagnostic_document.get('grasp_prescribed_body_diagnostic')
 if prescribed_body:
  assert a.protocol=='hold' and a.search
  modes={'fixed_root_locked_body':(True,True,True),'free_root_locked_body':(False,True,True),
         'fixed_root_body_reset':(True,False,True),'fixed_root_dynamic_body':(True,False,False)}
  assert set(prescribed_body)=={'mode'} and prescribed_body['mode'] in modes
  fixed_base,lock_body,reset_body=modes[prescribed_body['mode']]
  assert not diagnostic_document.get('grasp_transport_load') and not diagnostic_document.get('grasp_search_robustness')
  cfg.scene.robot.spawn.articulation_props.fix_root_link=fixed_base
  r['prescribed_body_constraint_diagnostic']=dict(settings=prescribed_body,
      method='Isolate fixed-base, body-limit and body-state-reset effects. Fingers and object remain dynamic with native gains, efforts and materials.',
      fixed_base=fixed_base,lock_body_joint_limits=lock_body,reset_body_every_step=reset_body,
      production_and_training_settings_changed=False,full_pickup_validated=False,
      may_seed_qualified_motion=False)
 numerical=diagnostic_document.get('grasp_numerical_diagnostic')
 if numerical:
  assert a.protocol=='hold' and a.search
  assert set(numerical)<= {'preset','position_iterations','velocity_iterations'}
  if numerical.get('preset'):apply_sonic_physics_overrides(cfg,preset=numerical['preset'])
  before={}
  for name,props in [('robot',cfg.scene.robot.spawn.articulation_props),('object',cfg.scene.object.spawn.rigid_props)]:
   before[name]={k:getattr(props,'solver_'+k+'_iteration_count') for k in ['position','velocity']}
   for kind in ['position','velocity']:
    count=numerical.get(kind+'_iterations')
    if count is not None:
     assert 1<=count<=64;setattr(props,'solver_'+kind+'_iteration_count',count)
  r['numerical_convergence_diagnostic']=dict(settings=numerical,original_iterations=before,physics_dt_s=cfg.sim.dt,production_and_training_settings_changed=False,full_pickup_validated=False)
 from isaaclab.sensors import ContactSensorCfg
 object_parts=[f'{s}_hand_{d}_{j}_link' for s in ['left','right'] for d,n in [('thumb',3),('index',2),('middle',2)] for j in range(n)]+[s+'_wrist_yaw_link' for s in ['left','right']]
 cfg.scene.object.spawn.activate_contact_sensors=True
 acquisition_requested=bool(diagnostic_document.get('grasp_acquisition_trajectory'))
 cfg.scene.grasp_object_contacts=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Object',update_period=0.,history_length=1,filter_prim_paths_expr=['{ENV_REGEX_NS}/Robot/'+name for name in object_parts])
 if acquisition_requested:
  assert a.protocol=='hold' and a.search and not prescribed_body and not numerical
  cfg.scene.grasp_object_contacts.track_contact_points=True;cfg.scene.grasp_object_contacts.max_contact_data_count_per_prim=512
  r['gravity']=list(cfg.sim.gravity)
 r['object_contact_filter_bodies']=object_parts
 r['object_contact_force_semantics']='SDK net/filtered NORMAL contact forces only; tangential friction is excluded. Root velocity is recorded for independent total-force estimates.'
 if a.protocol=='hold':
  # Isolate grasp mechanics from approach and preexisting torso/leg overlap.
  # The free object may contact only the two hands; this is never training physics.
  from pxr import Usd,UsdPhysics
  import omni.usd
  def isolated_spawn(original,asset):
   def spawn(prim_path,cfg,translation=None,orientation=None,**kwargs):
    result=original(prim_path,cfg,translation=translation,orientation=orientation,**kwargs)
    stage=omni.usd.get_context().get_stage();counts=[]
    for i in range(nenv):
     root=stage.GetPrimAtPath(f'/World/envs/env_{i}/'+asset)
     if not root.IsValid():continue
     paths=[]
     for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
      if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
      hand=any('_hand_' in str(part) or str(part).endswith('_wrist_yaw_link') for part in str(prim.GetPath()).split('/'))
      if asset=='Kitchen' or not hand:paths.append(str(prim.GetPath()))
     for path in paths:
      prim=stage.GetPrimAtPath(path)
      if prim.IsInstanceProxy():
       parent=prim.GetParent()
       while parent.IsInstanceProxy():parent=parent.GetParent()
       if parent.IsInstance():parent.SetInstanceable(False)
       prim=stage.GetPrimAtPath(path)
      UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
     counts.append(dict(env=i,disabled_colliders=len(paths)))
    r.setdefault('disabled_fixture_colliders',{})[asset]=counts
    print('HOLD_COLLIDERS',asset,counts,flush=True);return result
   return spawn
  cfg.scene.robot.spawn.func=isolated_spawn(cfg.scene.robot.spawn.func,'Robot')
  cfg.scene.kitchen.spawn.func=isolated_spawn(cfg.scene.kitchen.spawn.func,'Kitchen')
  import isaaclab.sim as sim
  from isaaclab.assets import RigidObjectCfg
  cfg.scene.grip_support=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/GripSupport',
      spawn=sim.CuboidCfg(size=(1.,1.,.02),rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True,disable_gravity=True),
          collision_props=sim.CollisionPropertiesCfg(),mass_props=sim.MassPropertiesCfg(mass=1000.),
          physics_material=sim.RigidBodyMaterialCfg(static_friction=.5,dynamic_friction=.5,restitution=0.)),
      init_state=RigidObjectCfg.InitialStateCfg(pos=(0.,0.,-5.)))
  r['hold_preload']=dict(duration_s=.3,method='Object rests on a temporary kinematic support while fingers close. Support is withdrawn; object pose and velocity are never reset after initial placement.')
  r['limitations'].append('Hold fixture disables non-hand robot colliders and room colliders before physics initialization. Global floor is a fall catch. No articulation-root pair filters are used. This is not training physics.')
 env=gym.make('Isaac-Motion-Tracking-Reconstruction-v0',cfg=cfg).unwrapped
 env.reset();robot,obj=env.scene['robot'],env.scene['object']
 if acquisition_requested:
  from native_collision_export import export_native_hand_hulls
  r['native_cooked_hand_geometry']=export_native_hand_hulls(env,a.output);save()
 if prescribed_body:assert robot.is_fixed_base==fixed_base
 body_names=list(env.motion_lib.joint_names);names=body_names+list(FINGER_NAMES)
 body=torch.tensor([robot.joint_names.index(n) for n in body_names],device=env.device)
 fingers=torch.tensor([robot.joint_names.index(n) for n in FINGER_NAMES],device=env.device)
 allidx=torch.cat([body,fingers]);lower=robot.data.soft_joint_pos_limits[:,fingers,0];upper=robot.data.soft_joint_pos_limits[:,fingers,1]
 manifest=env.motion_lib.manifest;lengths=torch.tensor([c['last_timestamp_s'] for c in manifest['clips']],device=env.device)[env.motion_ids]
 native_mass=obj.root_physx_view.get_masses().cpu().numpy().reshape(-1)
 expected_mass=np.array([manifest['clips'][i]['mass_kg'] for i in env.motion_ids.cpu().numpy()])
 np.testing.assert_allclose(native_mass,expected_mass,atol=1e-5,rtol=1e-5)
 r['native_object_mass_kg']=native_mass.tolist()
 ids=torch.arange(nenv,device=env.device);dt=env.physics_dt
 maxsteps=int((lengths.max().item()+.5)/dt)
 if a.protocol=='hold':maxsteps=int(1.5/dt)
 hold_times=torch.tensor([(c['contact_interval'][0]+c['contact_interval'][1])/60 for c in manifest['clips']],device=env.device)[env.motion_ids]
 sensor=env.scene['contact_forces']
 contactids=[i for i,n in enumerate(sensor.body_names) if 'hand_' in n]
 r['finger_dof_properties']={k:getattr(robot.data,k)[:,fingers].cpu().tolist() for k in ['joint_stiffness','joint_damping','joint_effort_limits']}
 r['joint_names']=names;r['body_force_source']='External state prescription; reactions not accounted for.';save()
 if a.protocol=='hold':
  # Positive control: overlap one actual object collision-part center with an
  # index-pad collision-part center. Zero contact response invalidates a hold
  # inference; it may expose filtering or shape-import problems.
  from reference_diagnostics import RegisteredModel
  initial=env.motion_lib.get_motion_state(env.motion_ids,hold_times)
  pose=torch.cat([initial['root_pos']+env.scene.env_origins,initial['root_rot']],dim=-1)
  joints=torch.cat([initial['dof_pos'],initial['finger_pos']],dim=-1)
  robot.write_root_pose_to_sim(pose);robot.write_root_velocity_to_sim(torch.zeros((nenv,6),device=env.device))
  robot.write_joint_state_to_sim(joints,torch.zeros_like(joints),joint_ids=allidx)
  robot.set_joint_position_target(joints,joint_ids=allidx)
  object_pose=initial['object_poses'].clone();control=[];support_pose=torch.zeros((nenv,7),device=env.device);support_pose[:,3]=1.
  references=Path(json.loads(a.assets.read_text())['reference_dir'])
  for i,clip in enumerate(manifest['clips']):
   eid=int((env.motion_ids==i).nonzero()[0,0]);model=RegisteredModel(references,clip)
   q=np.r_[initial['root_pos'][eid].cpu().numpy(),initial['root_rot'][eid].cpu().numpy(),joints[eid].cpu().numpy()]
   model.pose(q,initial['object_poses'][eid].cpu().numpy(),names,collisions=False)
   bottom=[]
   for gid in model.object_geoms:
    typ=model.m.geom_type[gid]
    if typ in (5,3):
     # MuJoCo cylinder/capsule: exact support along world vertical.
     axis=model.R@model.d.geom_xmat[gid].reshape(3,3)[:,2]
     center=model.R@model.d.geom_xpos[gid]+model.t;radius,half=model.m.geom_size[gid,:2]
     value=center[2]-abs(axis[2])*half-(radius if typ==3 else radius*np.sqrt(max(0.,1-axis[2]**2)))
     bottom.append(value)
    else:bottom.append(float(model.vertices(gid)[:,2].min()))
   owners=(env.motion_ids==i).nonzero().flatten()
   support_pose[owners,:3]=initial['object_poses'][owners,:3]+env.scene.env_origins[owners]
   support_pose[owners,2]=min(bottom)-.0102+env.scene.env_origins[owners,2]
   finger=next(g for g in model.hands['right']['index'] if model.m.body(model.m.geom_bodyid[g]).name.endswith('_1_link'))
   part=max(model.object_geoms,key=lambda g:model.m.geom_rbound[g])
   shift=model.R@(model.d.geom_xpos[finger]-model.d.geom_xpos[part])
   object_pose[eid,:3]+=torch.tensor(shift,device=env.device,dtype=object_pose.dtype)
   control.append(dict(clip=clip['clip'],env_id=eid,object_geom=model.m.geom(part).name,finger_geom=model.m.geom(finger).name,initial_object_translation_m=shift.tolist()))
  object_pose[:,:3]+=env.scene.env_origins;obj.write_root_pose_to_sim(object_pose);obj.write_root_velocity_to_sim(torch.zeros((nenv,6),device=env.device))
  env.sim.forward();env.scene.update(dt=dt);peak=torch.zeros(nenv,device=env.device)
  for _ in range(20):
   robot.write_root_pose_to_sim(pose);robot.write_root_velocity_to_sim(torch.zeros((nenv,6),device=env.device))
   robot.write_joint_state_to_sim(initial['dof_pos'],torch.zeros_like(initial['dof_pos']),joint_ids=body)
   env.scene.write_data_to_sim();env.sim.physics_sim_view.update_articulations_kinematic()
   r['articulation_kinematics_flushed_before_step']=True
   env.sim.step(render=False);env.scene.update(dt=dt)
   peak=torch.maximum(peak,torch.linalg.vector_norm(sensor.data.net_forces_w[:,contactids],dim=-1).max(-1).values)
  for item in control:item['peak_finger_net_contact_force_N']=float(peak[item['env_id']].item())
  r['positive_contact_control']=control;save();print('CONTACT_POSITIVE_CONTROL',json.dumps(control),flush=True)
 if a.search:
  prior=json.loads(a.assets.read_text()).get('grasp_force_prior')
  if prior:
   from native_force_validation import validate
   validate(env,robot,obj,body,fingers,hold_times,support_pose,r,a.output,prior)
  else:
   from native_grasp_search import search
   search(env,robot,obj,body,fingers,hold_times,support_pose,r,a.output)
 for bias in ([] if a.search else r['closure_biases_rad']):
  env.reset();frames=[]
  if a.protocol=='hold':
   initial=env.motion_lib.get_motion_state(env.motion_ids,hold_times)
   robot.write_root_pose_to_sim(torch.cat([initial['root_pos']+env.scene.env_origins,initial['root_rot']],dim=-1))
   robot.write_root_velocity_to_sim(torch.zeros((nenv,6),device=env.device))
   joints=torch.cat([initial['dof_pos'],initial['finger_pos']],dim=-1)
   robot.write_joint_state_to_sim(joints,torch.zeros_like(joints),joint_ids=allidx)
   object_pose=initial['object_poses'].clone();object_pose[:,:3]+=env.scene.env_origins
   obj.write_root_pose_to_sim(object_pose);obj.write_root_velocity_to_sim(torch.zeros((nenv,6),device=env.device))
   env.scene['grip_support'].write_root_pose_to_sim(support_pose)
   env.scene['grip_support'].write_root_velocity_to_sim(torch.zeros((nenv,6),device=env.device))
   env.sim.forward();env.scene.update(dt=dt)
  for step in range(maxsteps+1):
   stamp=step*dt-(.3 if a.protocol=='hold' else 0.);clock=hold_times if a.protocol=='hold' else torch.minimum(torch.full((6,),stamp,device=env.device),lengths)
   if a.protocol=='hold' and abs(stamp)<dt/2:
    withdrawn=support_pose.clone();withdrawn[:,2]-=2.
    env.scene['grip_support'].write_root_pose_to_sim(withdrawn)
   state=env.motion_lib.get_motion_state(env.motion_ids,clock)
   later=state if a.protocol=='hold' else env.motion_lib.get_motion_state(env.motion_ids,torch.minimum(clock+dt,lengths))
   close=torch.full((6,6),float(np.arctanh(bias/.25)) if bias else 0.,device=env.device)
   target=closure_residual_targets(state['finger_pos'],close,lower,upper)
   if step%4==0:
    actual=torch.cat([robot.data.root_pos_w-env.scene.env_origins,robot.data.root_quat_w,robot.data.joint_pos[:,allidx]],dim=-1)
    frames.append(dict(time=stamp,qpos=actual.cpu().numpy(),object_pose_wxyz=torch.cat([obj.data.root_pos_w-env.scene.env_origins,obj.data.root_quat_w],dim=-1).cpu().numpy(),
      reference_object=state['object_poses'].cpu().numpy(),finger_target=target.cpu().numpy(),finger_actual=robot.data.joint_pos[:,fingers].cpu().numpy(),
      finger_torque=robot.data.applied_torque[:,fingers].cpu().numpy(),finger_net_force=sensor.data.net_forces_w[:,contactids].cpu().numpy()))
   if step==maxsteps:break
   pose=torch.cat([state['root_pos']+env.scene.env_origins,state['root_rot']],dim=-1)
   linear=(later['root_pos']-state['root_pos'])/dt
   angular=math_utils.axis_angle_from_quat(math_utils.quat_mul(later['root_rot'],math_utils.quat_conjugate(state['root_rot'])))/dt
   robot.write_root_pose_to_sim(pose);robot.write_root_velocity_to_sim(torch.cat([linear,angular],dim=-1))
   robot.write_joint_state_to_sim(state['dof_pos'],(later['dof_pos']-state['dof_pos'])/dt,joint_ids=body)
   robot.set_joint_position_target(state['dof_pos'],joint_ids=body)
   robot.set_joint_position_target(target,joint_ids=fingers)
   env.scene.write_data_to_sim();env.sim.physics_sim_view.update_articulations_kinematic()
   r['articulation_kinematics_flushed_before_step']=True
   env.sim.step(render=False);env.scene.update(dt=dt)
   if step%400==0:print('FIXTURE_PROGRESS',bias,step,maxsteps,flush=True)
  for i,clip in enumerate(manifest['clips']):
   eid=int((env.motion_ids==i).nonzero()[0,0]);end=1.2 if a.protocol=='hold' else clip['last_timestamp_s']+.4
   data={k:np.stack([x[k][eid] for x in frames if x['time']<=end]) for k in frames[0] if k!='time'}
   data['time']=np.array([x['time'] for x in frames if x['time']<=end]);data['joint_names']=np.array(names)
   path=a.output/(clip['clip']+'_closure_'+str(bias).replace('.','p')+'.npz');np.savez(path,**data)
   mask=data['time']>=.2 if a.protocol=='hold' else (data['time']>=clip['contact_interval'][0]/30)&(data['time']<=clip['last_timestamp_s'])
   errors=np.linalg.norm(data['object_pose_wxyz'][:,:3]-data['reference_object'][:,:3],axis=1)
   row=dict(clip=clip['clip'],closure_bias_rad=bias,data=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
       maximum_object_lift_from_initial_m=float(data['object_pose_wxyz'][:,2].max()-data['object_pose_wxyz'][0,2]),
       maximum_object_drop_from_initial_m=float(data['object_pose_wxyz'][0,2]-data['object_pose_wxyz'][:,2].min()),
       mean_object_error_during_contact_m=float(errors[mask].mean()),final_object_error_m=float(errors[-1]),
       maximum_finger_torque_Nm=float(abs(data['finger_torque']).max()),
       mean_target_finger_error_during_contact_rad=float(abs(data['finger_actual'][mask]-data['finger_target'][mask]).mean()),
       maximum_finger_net_contact_force_N=float(np.linalg.norm(data['finger_net_force'],axis=-1).max()))
   r['cases'].append(row);save();print('FIXTURE_CASE',json.dumps(row),flush=True)
 r.update(complete=True,finished=time.time());save();print('GRASP_FIXTURE_COMPLETE',flush=True)
except BaseException:
 r['error']=traceback.format_exc();save();print(r['error'],flush=True);raise
finally:
 if env is not None:env.close()
 app.close()
