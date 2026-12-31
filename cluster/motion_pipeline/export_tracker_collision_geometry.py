"""Load the existing reconstruction scene and export its native collision hulls."""
import argparse,os
from pathlib import Path
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
for key in ['assets','output']:p.add_argument('--'+key,type=Path,required=True)
AppLauncher.add_app_launcher_args(p);a=p.parse_args();os.environ['HS_RECONSTRUCTION_ASSETS']=str(a.assets.resolve());launcher=AppLauncher(a);app=launcher.app;env=None
try:
    import gymnasium as gym,isaaclab_tasks
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from vla_sonic.physics_overrides import apply_sonic_physics_overrides,apply_hand_gain_override
    from vla_sonic.robot_29dof import apply_29dof_waist_override
    from native_collision_export import export_native_hand_hulls
    cfg=parse_env_cfg('Isaac-Motion-Tracking-Reconstruction-v0',device=a.device,num_envs=48);cfg.seed=0
    apply_sonic_physics_overrides(cfg);apply_hand_gain_override(cfg);apply_29dof_waist_override(cfg)
    a.output.mkdir(parents=True,exist_ok=False);env=gym.make('Isaac-Motion-Tracking-Reconstruction-v0',cfg=cfg).unwrapped;env.reset()
    result=export_native_hand_hulls(env,a.output)
    assert result['complete'],'Native collision export is incomplete; inspect its per-mesh errors. No proxy may be used.'
finally:
    if env is not None:env.close()
    app.close(wait_for_replicator=False)
