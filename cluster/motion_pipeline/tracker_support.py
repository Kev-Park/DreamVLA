"""Inspect imported static geometry and free-object support without a policy."""
import argparse,hashlib,json,os,time,traceback
from pathlib import Path
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--assets',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
AppLauncher.add_app_launcher_args(p)
a=p.parse_args();os.environ['HS_RECONSTRUCTION_ASSETS']=str(a.assets.resolve())
launcher=AppLauncher(a);app=launcher.app;env=None
a.output.mkdir(parents=True,exist_ok=False)
r=dict(complete=False,started=time.time(),purpose='Policy-free initialization/geometry diagnostic',clips=[],samples=[],
       assets_path=str(a.assets.resolve()),assets_sha256=hashlib.sha256(a.assets.read_bytes()).hexdigest())
def save(): (a.output/'report.json').write_text(json.dumps(r,indent=2,allow_nan=False))
try:
 import numpy as np,torch,gymnasium as gym,isaaclab_tasks
 from pxr import Usd,UsdGeom,UsdPhysics
 import omni.physx
 from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
 from vla_sonic.physics_overrides import apply_sonic_physics_overrides,apply_hand_gain_override
 from vla_sonic.robot_29dof import apply_29dof_waist_override
 cfg=parse_env_cfg('Isaac-Motion-Tracking-Reconstruction-v0',device=a.device,num_envs=6)
 cfg.seed=0;cfg.sim.enable_scene_query_support=True
 apply_sonic_physics_overrides(cfg);apply_hand_gain_override(cfg);apply_29dof_waist_override(cfg)
 env=gym.make('Isaac-Motion-Tracking-Reconstruction-v0',cfg=cfg).unwrapped
 env.reset();robot,obj=env.scene['robot'],env.scene['object']
 # Remove robot/object interactions for this support fixture. No policy is run,
 # and the object's measured initialization and room are left untouched.
 q=robot.data.root_state_w[:,:7].clone();q[:,:3]+=torch.tensor([4.,4.,2.],device=env.device)
 robot.write_root_pose_to_sim(q);robot.write_root_velocity_to_sim(torch.zeros((6,6),device=env.device))
 env.scene.write_data_to_sim();env.sim.forward()
 bundle=json.loads(a.assets.read_text());query=omni.physx.get_physx_scene_query_interface()
 cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_])
 for i,clip in enumerate(bundle['clips']):
  eid=int((env.motion_ids==i).nonzero()[0,0]);origin=env.scene.env_origins[eid].cpu().numpy()
  table_source=next(Path(k) for k in env.motion_lib.manifest['clips'][i]['capture_inputs'] if Path(k).name=='scene.xml')
  info=json.loads((table_source.parent/'collision_scene_receipt.json').read_text())
  name=next(x['geom_name'] for x in info['parametric_room_proxy_coverage'] if x['node']=='tabletop')
  index=[g['name'] for g in clip['colliders']['room']].index(name)
  stage=Usd.Stage.Open(clip['room']);parts=sorted([v for v in stage.GetDefaultPrim().GetChildren() if v.HasAPI(UsdPhysics.CollisionAPI)],key=lambda v:v.GetName())
  path=f'/World/envs/env_{eid}/Kitchen/'+parts[index].GetName()
  prim=env.scene.stage.GetPrimAtPath(path);bb=cache.ComputeWorldBound(prim).ComputeAlignedRange()
  r['clips'].append(dict(clip=clip['clip'],env_id=eid,origin=origin.tolist(),table_path=path,
   table_min_local=(np.array(bb.GetMin())-origin).tolist(),table_max_local=(np.array(bb.GetMax())-origin).tolist(),
   schemas=prim.GetAppliedSchemas(),collision_enabled=UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get(),
   initial_object_local=(obj.data.root_pos_w[eid].cpu().numpy()-origin).tolist(),
   initial_object_velocity=obj.data.root_state_w[eid,7:].cpu().tolist()))
 save()
 for step in range(81):
  if step%10==0:
   poses=(obj.data.root_pos_w-env.scene.env_origins).cpu().tolist()
   rays=[]
   for clip in r['clips']:
    origin=np.array(clip['origin'])+[0.,0.,1.2]
    hit=query.raycast_closest(tuple(map(float,origin)),(0.,0.,-1.),2.)
    rays.append({k:(str(v) if k in ('collision','rigidBody') else list(v) if k in ('position','normal') else v) for k,v in hit.items()})
   r['samples'].append(dict(time_s=step*env.physics_dt,object_local=poses,center_raycasts=rays));save()
  if step==80:break
  env.scene.write_data_to_sim();env.sim.step(render=False);env.scene.update(dt=env.physics_dt)
 r.update(complete=True,finished=time.time());save();print('SUPPORT_CHECK_COMPLETE',flush=True)
except BaseException:
 r['error']=traceback.format_exc();save();print(r['error'],flush=True);raise
finally:
 if env is not None:env.close()
 app.close()
