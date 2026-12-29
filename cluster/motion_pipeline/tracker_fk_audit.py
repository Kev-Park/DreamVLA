"""Compare reference FK and rigid-link collider bounds in MuJoCo and native Isaac."""
import argparse,hashlib,json,os,time,traceback
from pathlib import Path
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--assets',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
AppLauncher.add_app_launcher_args(p);a=p.parse_args();os.environ['HS_RECONSTRUCTION_ASSETS']=str(a.assets.resolve())
launcher=AppLauncher(a);app=launcher.app;env=None;a.output.mkdir(parents=True,exist_ok=False)
r=dict(complete=False,started=time.time(),comparisons=[],colliders=[],success_assessed=False)
def save():(a.output/'report.json').write_text(json.dumps(r,indent=2,allow_nan=False))
try:
 import numpy as np,torch,gymnasium as gym,isaaclab_tasks
 from pxr import Usd,UsdGeom,UsdPhysics
 from scipy.spatial.transform import Rotation
 from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
 from vla_sonic.physics_overrides import apply_sonic_physics_overrides,apply_hand_gain_override
 from vla_sonic.robot_29dof import apply_29dof_waist_override
 from vla_sonic.digit_control import FINGER_NAMES
 from reference_diagnostics import RegisteredModel
 cfg=parse_env_cfg('Isaac-Motion-Tracking-Reconstruction-v0',device=a.device,num_envs=6);cfg.seed=0
 apply_sonic_physics_overrides(cfg);apply_hand_gain_override(cfg);apply_29dof_waist_override(cfg)
 env=gym.make('Isaac-Motion-Tracking-Reconstruction-v0',cfg=cfg).unwrapped;env.reset()
 robot=env.scene['robot'];manifest=env.motion_lib.manifest
 models=[RegisteredModel(Path(json.loads(a.assets.read_text())['reference_dir']),c) for c in manifest['clips']]
 names=list(env.motion_lib.joint_names)+list(FINGER_NAMES)
 indices=[robot.joint_names.index(n) for n in names]
 r.update(assets_sha256=hashlib.sha256(a.assets.read_bytes()).hexdigest(),robot_usd=cfg.scene.robot.spawn.usd_path,
          body_names=robot.body_names,missing_bodies={})
 for fraction in [0.,.25,.5,.75,1.]:
  lengths=torch.tensor([c['last_timestamp_s'] for c in manifest['clips']],device=env.device)[env.motion_ids]
  state=env.motion_lib.get_motion_state(env.motion_ids,lengths*fraction)
  pose=torch.cat([state['root_pos']+env.scene.env_origins,state['root_rot']],dim=-1)
  positions=torch.cat([state['dof_pos'],state['finger_pos']],dim=-1)
  robot.write_root_pose_to_sim(pose);robot.write_root_velocity_to_sim(torch.zeros((6,6),device=env.device))
  robot.write_joint_state_to_sim(positions,torch.zeros_like(positions),joint_ids=indices)
  env.sim.forward();env.scene.update(dt=env.physics_dt)
  transforms=robot.root_physx_view.get_link_transforms().cpu().numpy()
  actual_joints=robot.root_physx_view.get_dof_positions().cpu().numpy()
  for i,clip in enumerate(manifest['clips']):
   eid=int((env.motion_ids==i).nonzero()[0,0]);model=models[i]
   q=np.r_[state['root_pos'][eid].cpu().numpy(),state['root_rot'][eid].cpu().numpy(),positions[eid].cpu().numpy()]
   model.pose(q,state['object_poses'][eid].cpu().numpy(),names)
   expected=model.d.xpos@model.R.T+model.t
   missing=[]
   for name in robot.body_names:
    bid=model.m.body(name).id if name in [model.m.body(j).name for j in range(model.m.nbody)] else None
    if bid is None:missing.append(name);continue
    j=robot.body_names.index(name);native=transforms[eid,j,:3]-env.scene.env_origins[eid].cpu().numpy()
    r['comparisons'].append(dict(clip=clip['clip'],fraction=fraction,body=name,native_position=native.tolist(),
       expected_position=expected[bid].tolist(),error_m=float(np.linalg.norm(native-expected[bid])),
       native_rotation=Rotation.from_quat(transforms[eid,j,3:]).as_matrix().tolist(),
       expected_rotation=(model.R@model.d.xmat[bid].reshape(3,3)).tolist(),
       joint_state_max_error_rad=float(np.max(abs(actual_joints[eid,indices]-positions[eid].cpu().numpy())))))
   r['missing_bodies'][clip['clip']]=missing
  save()
 # USD local collider bounds are static. Record their exact authored bodies and
 # API activation separately from FK; neither proves cooked PhysX shape equality.
 cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_])
 model=models[0];eid=int((env.motion_ids==0).nonzero()[0,0])
 for name in robot.body_names:
  if not any(k in name for k in ('hand','wrist')):continue
  body=env.scene.stage.GetPrimAtPath(f'/World/envs/env_{eid}/Robot/{name}')
  if not body.IsValid():continue
  native=[]
  for prim in Usd.PrimRange(body,Usd.TraverseInstanceProxies()):
   if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
   bb=cache.ComputeRelativeBound(prim,body).ComputeAlignedRange()
   native.append(dict(path=str(prim.GetPath()),type=prim.GetTypeName(),enabled=UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get(),
        low=list(bb.GetMin()),high=list(bb.GetMax()),schemas=prim.GetAppliedSchemas()))
  mjids=[g for g in range(model.m.ngeom) if model.m.body(model.m.geom_bodyid[g]).name==name and model.enabled(g)]
  compiled=[]
  for g in mjids:
   # Mesh/box/sphere bounds are measured in their rigid body frame.
   try:points=model.vertices(g)
   except ValueError as error:
    compiled.append(dict(geom=model.m.geom(g).name,unchecked=str(error)));continue
   local=(points-model.t)@model.R
   b=model.m.body(name).id;local=(local-model.d.xpos[b])@model.d.xmat[b].reshape(3,3)
   compiled.append(dict(geom=model.m.geom(g).name,low=local.min(0).tolist(),high=local.max(0).tolist()))
  r['colliders'].append(dict(body=name,native=native,mujoco=compiled))
 r['native_joint_frames']=[]
 root=env.scene.stage.GetPrimAtPath(f'/World/envs/env_{eid}/Robot')
 for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
  if not prim.IsA(UsdPhysics.Joint):continue
  j=UsdPhysics.Joint(prim)
  r['native_joint_frames'].append(dict(path=str(prim.GetPath()),type=prim.GetTypeName(),
      body0=[str(x) for x in j.GetBody0Rel().GetTargets()],body1=[str(x) for x in j.GetBody1Rel().GetTargets()],
      local_pos0=list(j.GetLocalPos0Attr().Get()),local_pos1=list(j.GetLocalPos1Attr().Get()),
      local_rot0=[j.GetLocalRot0Attr().Get().GetReal(),*j.GetLocalRot0Attr().Get().GetImaginary()],
      local_rot1=[j.GetLocalRot1Attr().Get().GetReal(),*j.GetLocalRot1Attr().Get().GetImaginary()]))
 r.update(complete=True,finished=time.time(),maximum_fk_error_m=max(x['error_m'] for x in r['comparisons']));save()
 print('FK_AUDIT_COMPLETE',r['maximum_fk_error_m'],flush=True)
except BaseException:
 r['error']=traceback.format_exc();save();print(r['error'],flush=True);raise
finally:
 if env is not None:env.close()
 app.close()
