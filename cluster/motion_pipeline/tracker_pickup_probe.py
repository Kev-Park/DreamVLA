"""Full approach/lift diagnostic with dynamic hands/object and native scene.

The root and 29 body joints are prescribed before each physics step; the
ordinary protocol allows within-step dynamic deflection. Fingers retain native
PD actuation and the object is initialized once, then freely simulated. This
tests manipulation under ideal body tracking, not robot balance or a policy.
No temporary supports, collider exclusions or object attachments are installed.
"""
import argparse, hashlib, json, os, time, traceback
from pathlib import Path
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--assets',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
AppLauncher.add_app_launcher_args(p)
a=p.parse_args();a.assets=a.assets.resolve();os.environ['HS_RECONSTRUCTION_ASSETS']=str(a.assets)
doc=json.loads(a.assets.read_text());settings=doc['pickup_probe'];count=len(settings['profiles'])
assert count>0 and count<=32
nenv=6*count;a.output.mkdir(parents=True,exist_ok=False)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
r=dict(complete=False,started=time.time(),protocol='full_trajectory_dynamic_object_pickup_v1',
       purpose=__doc__,assets_path=str(a.assets),assets_sha256=sha(a.assets),
       object_pose_writes_after_initialization=0,artificial_support=False,
       disabled_colliders=[],body_prescribed=True,policy_evaluated=False,
       training_gate_passed=False,profiles=settings['profiles'],cases=[])
def save():(a.output/'report.json').write_text(json.dumps(r,indent=2,allow_nan=False))
save();app=AppLauncher(a).app;env=None
try:
 import torch,numpy as np,gymnasium as gym,isaaclab_tasks
 from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
 from vla_sonic.physics_overrides import apply_sonic_physics_overrides,apply_hand_gain_override
 from vla_sonic.robot_29dof import apply_29dof_waist_override
 from vla_sonic.digit_control import FINGER_NAMES,closure_residual_targets
 import isaaclab.utils.math as math_utils
 from isaaclab.sensors import ContactSensorCfg
 cfg=parse_env_cfg('Isaac-Motion-Tracking-Reconstruction-v0',device=a.device,num_envs=nenv)
 cfg.seed=0;apply_sonic_physics_overrides(cfg);apply_hand_gain_override(cfg);apply_29dof_waist_override(cfg)
 body_constraint=doc.get('pickup_body_prescription_diagnostic')
 if body_constraint:
  assert body_constraint=={'mode':'fixed_root_locked_body'}
  assert all(not p.get('diagnostic_body_feedback_gain') and not p.get('diagnostic_collision_projection_margin_m') for p in settings['profiles'])
  cfg.scene.robot.spawn.articulation_props.fix_root_link=True
  r['prescribed_body_constraint_diagnostic']=dict(settings=body_constraint,
      method='Fixed root and body-joint limit centers updated to the moving reference every physics step; native dynamic fingers/free object and all scene colliders retained.',
      joint_limit_halfwidth_rad=1.e-6,production_and_training_settings_changed=False,
      may_qualify_training_reference=False,maximum_body_joint_displacement_rad=0.,maximum_root_position_error_m=0.)
 # One sensed rigid object against individual hand bodies: supported one-to-many
 # contact filtering, rather than an ambiguous multi-body net-force sum.
 parts=[f'{s}_hand_{d}_{j}_link' for s in ['left','right'] for d,n in [('thumb',3),('index',2),('middle',2)] for j in range(n)]
 from pxr import Usd,UsdPhysics
 native_stage=Usd.Stage.Open(cfg.scene.robot.spawn.usd_path)
 robot_parts=sorted({prim.GetName() for prim in Usd.PrimRange(native_stage.GetDefaultPrim(),Usd.TraverseInstanceProxies()) if prim.HasAPI(UsdPhysics.RigidBodyAPI)})
 all_contact_parts=parts+[name for name in robot_parts if name not in parts]
 cfg.scene.object.spawn.activate_contact_sensors=True
 cfg.scene.pickup_object_contacts=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Object',update_period=0.,history_length=1,
     track_contact_points=True,max_contact_data_count_per_prim=512,
     filter_prim_paths_expr=['{ENV_REGEX_NS}/Robot/'+name for name in all_contact_parts])
 env=gym.make('Isaac-Motion-Tracking-Reconstruction-v0',cfg=cfg).unwrapped
 robot,obj=env.scene['robot'],env.scene['object'];env.reset()
 if body_constraint:assert robot.is_fixed_base
 body_names=list(env.motion_lib.joint_names);names=body_names+list(FINGER_NAMES)
 body=torch.tensor([robot.joint_names.index(n) for n in body_names],device=env.device)
 fingers=torch.tensor([robot.joint_names.index(n) for n in FINGER_NAMES],device=env.device)
 allidx=torch.cat([body,fingers]);lower=robot.data.soft_joint_pos_limits[:,fingers,0];upper=robot.data.soft_joint_pos_limits[:,fingers,1]
 manifest=env.motion_lib.manifest;assignment=env.motion_ids.cpu().numpy()
 native_mass=obj.root_physx_view.get_masses().cpu().numpy().reshape(-1)
 expected_mass=np.array([manifest['clips'][i]['mass_kg'] for i in assignment])
 r['native_object_mass_kg']=native_mass.tolist();r['expected_object_mass_kg']=expected_mass.tolist();save()
 np.testing.assert_allclose(native_mass,expected_mass,atol=1e-5,rtol=1e-5)
 groups=[np.flatnonzero(assignment==i) for i in range(6)];assert all(len(g)==count for g in groups)
 support_geometries={};support_cache={}
 preload_bias=None
 if settings.get('diagnostic_preload_hypotheses'):
  bank=Path(settings['diagnostic_preload_hypotheses']);bank_report=json.loads((bank/'report.json').read_text());assert bank_report['complete']
  biases=[];evidence=[]
  for c in manifest['clips']:
   items=[v for v in bank_report['cases'] if v['clip']==c['clip']]
   if not items:
    biases.append(np.zeros(14));evidence.append(dict(clip=c['clip'],hypothesis=None,command_minus_physical_rad=[0.]*14,reason='No joint-preload hypothesis for this clip; no diagnostic preload applied'))
    continue
   assert len(items)==1,'Choose a single attributed preload hypothesis per clip'
   item=items[0];file=bank/item['data'];assert sha(file)==item['data_sha256']
   with np.load(file) as z:
    np.testing.assert_array_equal(z['joint_names'],names);bias=z['finger_target']-np.median(z['qpos'][-10:,36:],axis=0)
   for j,name in enumerate(FINGER_NAMES):
    if not any(name.startswith(s+'_') for s in c['active_hands']):bias[j]=0.
   biases.append(bias);evidence.append(dict(clip=c['clip'],file=str(file),sha256=sha(file),command_minus_physical_rad=bias.tolist()))
  preload_bias=torch.tensor(np.array(biases)[assignment],device=env.device,dtype=robot.data.joint_pos.dtype)
  r.update(diagnostic_preload_evidence=evidence,production_control_changed=False,
   diagnostic_preload_limitation='Independent joint target bias from a static native hypothesis; not necessarily representable by the six policy closure axes. Not installed in training and requires review before any production action-law change.')
 rounds=int(settings.get('search_rounds',1));assert 1<=rounds<=6
 schedule=settings.get('profile_schedule')
 if schedule:
  assert len(schedule)==rounds and all(len(p)==count for p in schedule)
 recorded=settings.get('record_env_ids',list(range(nenv)))
 assert recorded and len(set(recorded))==len(recorded) and all(type(v) is int and 0<=v<nenv for v in recorded)
 pre_ids=settings.get('pre_step_native_link_env_ids',[])
 assert len(set(pre_ids))==len(pre_ids) and all(i in recorded for i in pre_ids)
 if pre_ids:r['pre_step_native_link_telemetry']=dict(environment_ids=pre_ids,scope='Read-only link-pose capture after prescribed body writes/FK flush and before the next physics step; no controls or physics modified',alignment='pre-step arrays at time[i] precede SDK/post-step records at time[i+1]. Last array repeats the terminal post-step pose and has no following step.')
 r['recorded_environment_selection']=[dict(env_id=i,clip=manifest['clips'][int(assignment[i])]['clip'],profile_slot=int(np.flatnonzero(groups[int(assignment[i])]==i)[0])) for i in recorded]
 if settings.get('matched_slot_source'):
  match=settings['matched_slot_source'];assert len(recorded)==1 and r['recorded_environment_selection'][0]=={k:match[k] for k in ['env_id','clip','profile_slot']}
  r['matched_slot_source']=match
 r.update(search_rounds=rounds,search_seed=int(settings.get('search_seed',301230)),trials_reset_between_replays=True,search_method='Bounded complete-replay control search; incumbent retained; no geometry or policy changes',
          search_contact_cost=dict(hand_limit_m=.003,nonhand_limit_m=.001,hand_excess_weight=20.,nonhand_excess_weight=40.,missing_sdk_telemetry='Historical task-only cost; cannot qualify training',trained_policy_reward_changed=False))
 if schedule:r['search_method']='Explicit matched-slot complete-replay schedule with bracketing source controls; all scene contexts simulated, selected actor recorded; no adaptive proposal search'
 for iteration in range(rounds):
  if schedule:settings['profiles']=schedule[iteration]
  elif iteration:
   from pickup_control_search import proposals
   settings['profiles']=proposals(r['cases'],manifest,iteration,count,r['search_seed'])
  env.reset();env.sim.forward();env.scene.update(dt=env.physics_dt)
  assert np.array_equal(assignment,env.motion_ids.cpu().numpy()),'Reset changed the attributed scene assignment'
  profiles=[]
  for i in range(nenv):
   clip=int(assignment[i]);slot=int(np.flatnonzero(groups[clip]==i)[0]);profile=settings['profiles'][slot];timing=profile.get('per_clip_timing',{}).get(manifest['clips'][clip]['clip'],profile)
   values=profile.get('per_clip',{}).get(manifest['clips'][clip]['clip'],profile.get('parameters',[0.]*8))
   assert len(values)==8;profiles.append(dict(label=profile['label'],parameters=values,ramp=timing.get('ramp',False),time_offset_s=timing.get('time_offset_s',0.),ramp_duration_s=timing.get('ramp_duration_s',.65),closure_time_offset_s=timing.get('closure_time_offset_s',timing.get('time_offset_s',0.)),closure_ramp_duration_s=timing.get('closure_ramp_duration_s',timing.get('ramp_duration_s',.65)),diagnostic_body_feedback_gain=profile.get('diagnostic_body_feedback_gain',0.),diagnostic_collision_projection_margin_m=profile.get('per_clip_collision_projection_margin_m',{}).get(manifest['clips'][clip]['clip'],profile.get('diagnostic_collision_projection_margin_m',0.)),velocity_lead_s=timing.get('velocity_lead_s',0.),diagnostic_preload_scale=profile.get('diagnostic_preload_scale',0.),finger_reference_advance_frames=timing.get('finger_reference_advance_frames',0),playback_rate=timing.get('playback_rate',profile.get('playback_rate',1.))))
  for eid,profile in enumerate(profiles):
   profile['diagnostic_finger_contact_projection']=eid in settings.get('finger_contact_projection_env_ids',[])
  arm_bank=None
  if settings.get('arm_reference_banks'):
   assert rounds==1 and not schedule and not body_constraint
   assert not any(p['diagnostic_body_feedback_gain'] or p['diagnostic_collision_projection_margin_m'] or p['playback_rate']!=1. for p in profiles)
   from arm_reference_bank import ArmReferenceBank
   arm_bank=ArmReferenceBank(env,settings['arm_reference_banks'],assignment,groups)
   r['unmaterialized_arm_reference_variants']=arm_bank.specs
  finger_bank=None
  if any(p.get('finger_reference_variants') for p in settings['profiles']):
   assert (rounds==1 or schedule) and preload_bias is None
   assert all(p['playback_rate']==1. and p['velocity_lead_s']==0. and p['finger_reference_advance_frames']==0 and p['diagnostic_body_feedback_gain']==0. and p['diagnostic_collision_projection_margin_m']==0. and p['diagnostic_preload_scale']==0. for p in profiles)
   from finger_reference_bank import FingerReferenceBank
   finger_bank=FingerReferenceBank(env,settings['profiles'],assignment,groups,list(FINGER_NAMES))
   r['unmaterialized_finger_reference_variants']=finger_bank.specs
  if schedule:
   r.setdefault('unmaterialized_finger_reference_variants_by_iteration',[]).append(finger_bank.specs if finger_bank else [None]*nenv)
  offset=torch.tensor([v['parameters'][:6] for v in profiles],device=env.device)
  opposition=torch.tensor([v['parameters'][6:] for v in profiles],device=env.device)
  ramp=torch.tensor([v['ramp'] for v in profiles],device=env.device)
  starts=torch.tensor([manifest['clips'][i]['contact_interval'][0]/30 for i in assignment],device=env.device)
  starts+=torch.tensor([v['time_offset_s'] for v in profiles],device=env.device)
  durations=torch.tensor([v['ramp_duration_s'] for v in profiles],device=env.device)
  closure_starts=torch.tensor([manifest['clips'][i]['contact_interval'][0]/30 for i in assignment],device=env.device)+torch.tensor([v['closure_time_offset_s'] for v in profiles],device=env.device)
  closure_durations=torch.tensor([v['closure_ramp_duration_s'] for v in profiles],device=env.device)
  assert (closure_durations>0).all()
  leads=torch.tensor([v['velocity_lead_s'] for v in profiles],device=env.device)
  preload_scale=torch.tensor([v['diagnostic_preload_scale'] for v in profiles],device=env.device)
  assert ((preload_scale>=0)&(preload_scale<=1.5)).all()
  if preload_scale.any():assert preload_bias is not None,'Missing attributed preload hypotheses'
  assert ((leads>=0)&(leads<=.15)).all()
  if (durations<=0).any():raise ValueError('Nonpositive grasp acquisition duration')
  lengths=torch.tensor([manifest['clips'][i]['last_timestamp_s'] for i in assignment],device=env.device)
  time_bank=None
  if settings.get('time_reference_bank'):
   assert not (arm_bank or finger_bank or body_constraint or schedule) and rounds==1
   assert all(v['parameters']==[0.]*8 and v['playback_rate']==1. and not any(v[k] for k in
    ('diagnostic_preload_scale','velocity_lead_s','finger_reference_advance_frames','diagnostic_finger_contact_projection',
     'diagnostic_body_feedback_gain','diagnostic_collision_projection_margin_m')) for v in profiles)
   from time_reference_bank import TimeReferenceBank
   time_bank=TimeReferenceBank(env,settings['time_reference_bank'],groups,lengths)
   r['unmaterialized_time_reference_bank']=time_bank.spec
  rates=torch.tensor([v['playback_rate'] for v in profiles],device=env.device,dtype=robot.data.joint_pos.dtype)
  assert ((rates>=.25)&(rates<=1.)).all()
  if (rates!=1.).any():
   assert rounds==1,'Timing diagnostics must not mix unrecorded clock changes with adaptive search'
   r['timing_diagnostic']=dict(reference_clock='physical simulation time multiplied by per-case playback rate',training_references_modified=False,physics_gains_and_mass_unchanged=True)
  advance_frames=torch.tensor([v['finger_reference_advance_frames'] for v in profiles],device=env.device,dtype=robot.data.joint_pos.dtype)
  assert ((advance_frames>=0)&(advance_frames<=4)&(advance_frames==advance_frames.round())).all()
  assert not ((advance_frames>0)&(leads>0)).any(),'Do not combine two lag-compensation proposals'
  advances=advance_frames/30
  active_mask=torch.tensor([[any(name.startswith(s+'_') for s in manifest['clips'][i]['active_hands']) for name in FINGER_NAMES] for i in assignment],device=env.device)
  release_start=torch.tensor([manifest['clips'][i].get('contact_release_evidence',{}).get('finger_opening_interval_frames',[30000000,30000030])[0]/30 for i in assignment],device=env.device)
  release_end=torch.tensor([manifest['clips'][i].get('contact_release_evidence',{}).get('finger_opening_interval_frames',[30000000,30000030])[1]/30 for i in assignment],device=env.device)
  if advance_frames.any() or (rates!=1.).any():
   shifted=env.motion_lib.get_motion_state(env.motion_ids,torch.minimum(advances,lengths))['finger_pos']
   next_shifted=env.motion_lib.get_motion_state(env.motion_ids,torch.minimum(advances+env.step_dt*rates,lengths))['finger_pos']
   mask=(active_mask&(advance_frames[:,None]>0))|(rates[:,None]!=1.)
   robot.write_joint_state_to_sim(torch.where(mask,shifted,robot.data.joint_pos[:,fingers]),torch.where(mask,(next_shifted-shifted)/env.step_dt,robot.data.joint_vel[:,fingers]),joint_ids=fingers)
   env.sim.forward();env.scene.update(dt=env.physics_dt)
   if advance_frames.any():r['unmaterialized_reference_variant']=dict(kind='Advance active-hand reference joints by an integer number of source frames; body/object clock unchanged',requires_materialized_reference_collision_audit_and_native_replay=True,production_action_law_changed=False)
  sensor=env.scene['pickup_object_contacts'];dt=env.physics_dt;frames=[]
  pre_history={eid:[] for eid in pre_ids}
  body_feedback=None
  if any(v['diagnostic_collision_projection_margin_m'] for v in profiles):
   assert rounds==1 and not any(v['diagnostic_body_feedback_gain'] for v in profiles)
   from pickup_collision_feedback import CollisionFeedback
   body_feedback=CollisionFeedback(env,robot,manifest,doc,profiles,assignment,body_names,body)
   r['diagnostic_body_feedback']=dict(method='Offline predictive geometry projection using measured native object/fingers. Not a fixed-reference witness; freeze body targets and revalidate without feedback.',maximum_joint_offset_rad=.18,maximum_residual_speed_rad_s=2.,maximum_object_deviation_m=.05,root_legs_waist_finger_drives_and_independent_object_reference_unchanged=True,activation='After 50 ms of two-hand contact above 3 cm measured/reference lift; acquisition commands preserved',training_control_unchanged=True)
  elif any(v['diagnostic_body_feedback_gain'] for v in profiles):
   assert rounds==1
   from pickup_body_feedback import BodyFeedback
   body_feedback=BodyFeedback(env,robot,manifest,doc,profiles,assignment,body_names,body)
   r['diagnostic_body_feedback']=dict(method='Offline bounded object-correlated arm corrections; never a fixed-reference feasibility witness. Materialize commands and replay without feedback.',maximum_joint_offset_rad=.18,maximum_feedback_position_error_m=.05,maximum_feedback_rotation_error_rad=.2,training_control_unchanged=True)
  finger_feedback=None
  velocity_target_ids=settings.get('body_velocity_target_env_ids',[])
  if velocity_target_ids:
   assert not finger_feedback and not body_feedback and not body_constraint and not settings.get('finger_contact_projection_env_ids')
   assert rounds==1 and all(type(i) is int and 0<=i<nenv for i in velocity_target_ids)
   r['diagnostic_body_velocity_target']=dict(scope='Replay-servo diagnostic only; cannot qualify a training reference',selected_environment_ids=velocity_target_ids,method='Set body drive velocity targets to the same prescribed body velocities already written to articulation state. Native gains, limits, finger commands, free object and scene unchanged.')
  if settings.get('finger_contact_projection_env_ids'):
   assert rounds==1 and finger_bank is None and body_feedback is None and not body_constraint
   assert all(v['parameters']==[0.]*8 and v['playback_rate']==1. and not v['diagnostic_preload_scale'] and not v['velocity_lead_s'] and not v['finger_reference_advance_frames'] for v in profiles)
   from pickup_finger_feedback import FingerFeedback
   finger_feedback=FingerFeedback(env,robot,manifest,doc,profiles,assignment,names,fingers,all_contact_parts)
   r['diagnostic_finger_feedback']=dict(method=FingerFeedback.__module__,scope='Offline motor-reference synthesis only; freeze and replay without feedback before qualification',depth_target_m=.0015,maximum_motor_offset_rad=.12,maximum_offset_rate_rad_s=.6,production_policy_and_actuation_unchanged=True)
  r.update(joint_names=names,contact_filter_bodies=parts,robot_contact_filter_bodies=all_contact_parts,reference_manifest_sha256=sha(Path(doc['reference_dir'])/'manifest.json'),
           finger_target_limits_rad=dict(names=list(FINGER_NAMES),lower=lower[0].cpu().tolist(),upper=upper[0].cpu().tolist()),
           physics_dt_s=dt,finger_gains={k:getattr(robot.data,k)[:,fingers].cpu().tolist() for k in ['joint_stiffness','joint_damping','joint_effort_limits']},
           gravity=list(cfg.sim.gravity),scene_collisions='Unmodified production scene and robot',
           raw_states_rate_hz=1/dt,native_link_names=list(robot.body_names),
           terminal_hold_duration_s=2.,terminal_hold_reference='Unchanged final pose and hand commands; object remains free')
  save();maximum=int(np.ceil((float((lengths/rates).max())+2.05)/dt))
  # No env.step/reset inside replay: episode termination cannot reset the object.
  for step in range(maximum+1):
   stamp=step*dt;clock=torch.minimum(torch.full((nenv,),stamp,device=env.device)*rates,lengths)
   state=env.motion_lib.get_motion_state(env.motion_ids,clock)
   later_clock=torch.minimum(clock+dt*rates,lengths)
   later=env.motion_lib.get_motion_state(env.motion_ids,later_clock)
   if time_bank:
    time_bank.apply(state,clock)
    time_bank.apply(later,later_clock)
   if arm_bank:
    state['dof_pos']=arm_bank.apply(state['dof_pos'],clock)
    later['dof_pos']=arm_bank.apply(later['dof_pos'],later_clock)
   u=torch.clamp((clock-(starts-durations))/durations,0.,1.);blend=u*u*u*(10+u*(-15+6*u));blend=torch.where(ramp,blend,torch.ones_like(blend))
   release_u=torch.clamp((clock-release_start)/(release_end-release_start),0.,1.)
   blend*=1-release_u**3*(10+release_u*(-15+6*release_u))
   closure_u=torch.clamp((clock-(closure_starts-closure_durations))/closure_durations,0.,1.)
   closure_blend=closure_u**3*(10+closure_u*(-15+6*closure_u));closure_blend=torch.where(ramp,closure_blend,torch.ones_like(closure_blend))
   closure_blend*=1-release_u**3*(10+release_u*(-15+6*release_u))
   advanced=env.motion_lib.get_motion_state(env.motion_ids,torch.minimum(clock+advances,lengths))['finger_pos']
   ref=torch.where(active_mask,advanced,state['finger_pos']).clone()
   if finger_bank:ref=finger_bank.apply(ref,clock)
   ref[:,0]+=opposition[:,0]*blend;ref[:,7]+=opposition[:,1]*blend
   if preload_bias is not None:ref+=preload_bias*preload_scale[:,None]*blend[:,None]
   # Diagnostic feedforward stays within the existing six closure axes/range.
   # It compensates actuator lag without prescribing the physical finger state
   # or changing the stored motion, gains, policy, or production action law.
   future=env.motion_lib.get_motion_state(env.motion_ids,torch.minimum(clock+leads*rates,lengths))['finger_pos']
   from vla_sonic.digit_control import DIGIT_GROUPS
   lead_delta=future-state['finger_pos'];feedforward=[]
   for j,group in enumerate(DIGIT_GROUPS):
    cols=group[1:] if j%3==0 else group
    sign=(1. if j%3==0 else -1.)*(1. if j<3 else -1.)
    feedforward.append(sign*lead_delta[:,list(cols)].mean(-1))
   requested=offset*closure_blend[:,None]+torch.stack(feedforward,-1)
   correction=torch.atanh(torch.clamp(requested/.25,-.999,.999))
   target=closure_residual_targets(ref,correction,lower,upper)
   body_target,body_velocity=(body_feedback.target(state,clock,dt) if body_feedback else (state['dof_pos'],(later['dof_pos']-state['dof_pos'])/dt))
   if body_feedback:
    active_feedback=body_feedback.gain*body_feedback.lifted>0
    body_velocity=torch.where(active_feedback[:,None],body_velocity,(later['dof_pos']-state['dof_pos'])/dt)
   forces=sensor.data.force_matrix_w
   if forces is None:raise ValueError('Missing object-to-hand force filter; cannot establish pickup contact evidence')
   native_links=robot.root_physx_view.get_link_transforms()
   _,_,_,contact_separation,contact_count,contact_start=sensor.contact_physx_view.get_contact_data(dt=dt)
   contact_counts=contact_count.reshape(-1);contact_starts=contact_start.reshape(-1)
   rows=torch.repeat_interleave(torch.arange(len(contact_counts),device=env.device),contact_counts)
   flat=contact_starts[rows]+torch.arange(len(rows),device=env.device)-(contact_counts.cumsum(0)-contact_counts).repeat_interleave(contact_counts)
   separation=torch.ones(len(contact_counts),device=env.device,dtype=target.dtype)
   separation.scatter_reduce_(0,rows,contact_separation.reshape(-1)[flat],reduce='amin',include_self=True)
   separation=sensor._view_rows(separation,len(all_contact_parts)).reshape(nenv,len(all_contact_parts))
   if finger_feedback:target=torch.maximum(lower,torch.minimum(upper,finger_feedback.target(target,state,clock,separation,dt)))
   tensors=dict(reference_time=clock,
     native_link_position=native_links[:,:,:3]-env.scene.env_origins[:,None,:],
     native_link_quaternion_wxyz=native_links[:,:,[6,3,4,5]],
     qpos=torch.cat([robot.data.root_pos_w-env.scene.env_origins,robot.data.root_quat_w,robot.data.joint_pos[:,allidx]],dim=-1),
     object_pose_wxyz=torch.cat([obj.data.root_pos_w-env.scene.env_origins,obj.data.root_quat_w],dim=-1),
     object_velocity=obj.data.root_state_w[:,7:],reference_object=state['object_poses'],
     body_target=body_target,native_contact_min_separation=separation,finger_target=target,finger_controller_reference=ref,finger_torque=robot.data.applied_torque[:,fingers],
     object_hand_force=forces.squeeze(1)[:,:len(parts)],object_robot_force=forces.squeeze(1),
     object_total_contact_force=sensor.data.net_forces_w.squeeze(1),
     object_environment_contact_force=sensor.data.net_forces_w.squeeze(1)-forces.squeeze(1).sum(dim=1),
     object_robot_contact_position=sensor.data.contact_pos_w.squeeze(1)-env.scene.env_origins[:,None,:])
   assert len({v.dtype for v in tensors.values()})==1
   packed=torch.cat([v.reshape(nenv,-1) for v in tensors.values()],dim=-1).cpu().numpy()
   snapshot={};cursor=0
   for key,value in tensors.items():
    size=value.numel()//nenv;snapshot[key]=packed[:,cursor:cursor+size].reshape(tuple(value.shape));cursor+=size
    if step==0:np.testing.assert_array_equal(snapshot[key],value.cpu().numpy())
   if step==0:r['raw_snapshot_transport']='One combined GPU-to-CPU copy per physics step; first snapshot bitwise checked against individual fields';save()
   frames.append(dict(time=stamp,**snapshot))
   if step==maximum:
    for eid in pre_ids:pre_history[eid].append(np.c_[snapshot['native_link_position'][eid],snapshot['native_link_quaternion_wxyz'][eid]])
    break
   if body_constraint:
    # The measured deviations remain explicit: joint limits are solver
    # constraints, not an assumption of mathematically exact kinematics.
    evidence=r['prescribed_body_constraint_diagnostic']
    evidence['maximum_body_joint_displacement_rad']=max(evidence['maximum_body_joint_displacement_rad'],float(abs(robot.data.joint_pos[:,body]-body_target).max().item()))
    evidence['maximum_root_position_error_m']=max(evidence['maximum_root_position_error_m'],float(torch.linalg.vector_norm(robot.data.root_pos_w-env.scene.env_origins-state['root_pos'],dim=-1).max().item()))
    robot.write_joint_position_limit_to_sim(torch.stack([body_target-1.e-6,body_target+1.e-6],dim=-1),joint_ids=body,warn_limit_violation=False)
   pose=torch.cat([state['root_pos']+env.scene.env_origins,state['root_rot']],dim=-1)
   linear=(later['root_pos']-state['root_pos'])/dt
   angular=math_utils.axis_angle_from_quat(math_utils.quat_mul(later['root_rot'],math_utils.quat_conjugate(state['root_rot'])))/dt
   robot.write_root_pose_to_sim(pose);robot.write_root_velocity_to_sim(torch.cat([linear,angular],dim=-1))
   robot.write_joint_state_to_sim(body_target,body_velocity,joint_ids=body)
   robot.set_joint_position_target(body_target,joint_ids=body);robot.set_joint_position_target(target,joint_ids=fingers)
   if velocity_target_ids:
    drive_velocity=torch.zeros_like(body_velocity);drive_velocity[velocity_target_ids]=body_velocity[velocity_target_ids]
    robot.set_joint_velocity_target(drive_velocity,joint_ids=body)
   env.scene.write_data_to_sim()
   # Directly written articulation coordinates must reach link/shape FK before
   # collision solving. This advances no time and writes no object/finger pose.
   env.sim.physics_sim_view.update_articulations_kinematic()
   if pre_ids:
    pre_links=robot.root_physx_view.get_link_transforms()[pre_ids]
    pre_values=torch.cat([pre_links[:,:,:3]-env.scene.env_origins[pre_ids,None,:],pre_links[:,:,[6,3,4,5]]],dim=-1).cpu().numpy()
    for j,eid in enumerate(pre_ids):pre_history[eid].append(pre_values[j].copy())
   env.sim.step(render=False);env.scene.update(dt=dt)
   if step%400==0:print('PICKUP_PROGRESS',step,maximum,flush=True)
  r['articulation_kinematics_flushed_before_step']=True
  if finger_bank:r['finger_bank_identical_reference_max_error_rad']=finger_bank.maximum_baseline_error_rad
  r['native_contact_separation_scope']='Minimum SDK contact separation per robot-body filter, in meters; +1 sentinel denotes no contact. Collision-stage data and post-step geometry are distinct diagnostics.'
  for eid,profile in enumerate(profiles):
   if eid not in recorded:continue
   c=manifest['clips'][int(assignment[eid])]
   if time_bank:
    c=dict(c,last_timestamp_s=time_bank.end[eid])
   keep=np.array([v['time']<=c['last_timestamp_s']/profile['playback_rate']+2. for v in frames])
   data={key:np.stack([v[key][eid] for v in frames])[keep] for key in frames[0] if key!='time'}
   data['time']=np.array([v['time'] for v in frames])[keep];data['joint_names']=np.array(names)
   if eid in pre_history:
    assert len(pre_history[eid])==len(frames)
    native_pre=np.stack(pre_history[eid])[keep]
    data.update(pre_step_native_link_position=native_pre[:,:,:3],pre_step_native_link_quaternion_wxyz=native_pre[:,:,3:])
   path=a.output/f"{c['clip']}_profile{int(np.flatnonzero(groups[int(assignment[eid])]==eid)[0])}_iteration{iteration}.npz";np.savez(path,**data)
   actual=data['object_pose_wxyz'];expected=data['reference_object'];delta=actual[:,:3]-expected[:,:3]
   reference_lift=expected[:,2]-expected[0,2];liftmask=reference_lift>max(.01,.25*float(reference_lift.max()))
   angle=2*np.arccos(np.clip(abs((actual[:,3:]*expected[:,3:]).sum(-1)),0.,1.))
   forces=np.linalg.norm(data['object_hand_force'],axis=-1)
   force_by_hand={side:forces[:,[j for j,n in enumerate(parts) if n.startswith(side+'_')]].sum(-1) for side in c['active_hands']}
   contact=np.logical_and.reduce([v>.1 for v in force_by_hand.values()])
   row=dict(clip=c['clip'],env_id=eid,search_iteration=iteration,profile=profile,data=path.name,data_sha256=sha(path),
     maximum_object_lift_m=float(actual[:,2].max()-actual[0,2]),reference_lift_m=float(reference_lift.max()),
     lift_frames=int(liftmask.sum()),mean_error_during_lift_m=float(np.linalg.norm(delta[liftmask],axis=-1).mean()) if liftmask.any() else None,
     close_to_reference_during_lift_fraction=float((np.linalg.norm(delta[liftmask],axis=-1)<.05).mean()) if liftmask.any() else None,
     mean_orientation_error_during_lift_rad=float(angle[liftmask].mean()) if liftmask.any() else None,
     both_required_hands_contact_fraction_during_lift=float(contact[liftmask].mean()) if liftmask.any() else None,
     peak_object_contact_force_N={side:float(v.max()) for side,v in force_by_hand.items()},
     final_object_error_m=float(np.linalg.norm(delta[-1])),reference_sha256=c['reference_sha256'],
     object_asset_sha256=sha(doc['clips'][int(assignment[eid])]['object']),room_asset_sha256=sha(doc['clips'][int(assignment[eid])]['room']),
     numeric_pickup_screen_only=False,training_gate_passed=False)
   non_grasp=[j for j,name in enumerate(all_contact_parts) if not ('_hand_' in name or name.endswith('_wrist_yaw_link') or name.endswith('_rubber_hand'))]
   body_forces=np.linalg.norm(data['object_robot_force'][:,non_grasp],axis=-1)
   row['peak_non_hand_robot_contact_force_N']=float(body_forces.max(initial=0.))
   row['non_hand_contact_body_peaks_N']={all_contact_parts[non_grasp[j]]:float(body_forces[:,j].max()) for j in range(len(non_grasp)) if body_forces[:,j].max()>.1}
   grasp=[j for j,name in enumerate(all_contact_parts) if any(name.startswith(s+'_hand_') or name in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in c['active_hands'])]
   other=[j for j in range(len(all_contact_parts)) if j not in grasp]
   depth=np.maximum(0.,-data['native_contact_min_separation'])
   row['maximum_native_hand_object_penetration_m']=float(depth[:,grasp].max(initial=0.))
   row['maximum_native_nonhand_object_penetration_m']=float(depth[:,other].max(initial=0.))
   if finger_bank and finger_bank.specs[eid] is not None:row['finger_reference_variant']=finger_bank.specs[eid]
   if schedule and iteration:
    from matched_replay_metrics import prefix_comparison
    baseline,=[v for v in r['cases'] if v['env_id']==eid and v['search_iteration']==0]
    with np.load(a.output/baseline['data']) as base:row['matched_control_prefix']=prefix_comparison(base,data)
    row['matched_control_prefix'].update(baseline_data=baseline['data'],baseline_sha256=baseline['data_sha256'])
   # A diagnostic screen, never the sole promotion criterion. Offline geometry,
   # native support/contact evidence and the video comparison are still required.
   row['numeric_pickup_screen_only']=bool(row['reference_lift_m']>.01 and row['maximum_object_lift_m']>=.8*row['reference_lift_m'] and
     row['close_to_reference_during_lift_fraction']>=.8 and row['both_required_hands_contact_fraction_during_lift']>=.8)
   # Height remains high after table placement. Do not count the subsequent
   # supported release as missing two-hand carry contact. This postprocessing
   # changes no simulator state, native controls or qualification thresholds.
   from pickup_task_screen import SupportGeometry,task_metrics
   if c['clip'] not in support_geometries:
    from reference_diagnostics import RegisteredModel
    model=RegisteredModel(Path(doc['reference_dir']),c);_,Q,O,model_names=model.load()
    support_geometries[c['clip']]=SupportGeometry(model,Q,O,model_names)
   key=(c['clip'],len(data['time']),profile['playback_rate'])
   if time_bank:key+=(eid,)
   if key not in support_cache:support_cache[key]=(data['reference_object'].copy(),support_geometries[c['clip']].mask(data['reference_object']))
   expected_path,supported=support_cache[key];np.testing.assert_array_equal(expected_path,data['reference_object'])
   row['unsupported_carry_task_metrics'],task_pass=task_metrics(data,c,parts,supported)
   row['legacy_height_only_numeric_pickup_screen']=row['numeric_pickup_screen_only']
   row['numeric_pickup_screen_only']=task_pass
   row['numeric_pickup_screen_scope']='v2: unsupported reference carry, required-hand contact, native unsupported load, near reference, stable supported/held endpoint; no collision or visual qualification'
   r['cases'].append(row);save();print('PICKUP_CASE',json.dumps(row),flush=True)
 if body_feedback is not None and hasattr(body_feedback,'statistics'):r['diagnostic_body_feedback']['projection_statistics']=body_feedback.statistics
 if finger_feedback is not None:r['diagnostic_finger_feedback']['statistics']=finger_feedback.statistics
 r.update(complete=True,finished=time.time());save()
except BaseException:
 r['error']=traceback.format_exc();save();print(r['error'],flush=True);raise
finally:
 if env is not None:env.close()
 app.close()
