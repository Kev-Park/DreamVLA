"""Checksum-bound wrist approach and finger-drive proposals for hold diagnostics."""
from pathlib import Path
import numpy as np
import torch
from reference_diagnostics import digest


class AcquisitionTrajectory:
    def __init__(self,spec,env,groups,episode_root,episode_joints,targets,names):
        path=Path(spec['path']);assert digest(path)==spec['sha256']
        clip=next(i for i,c in enumerate(env.motion_lib.manifest['clips']) if c['clip']==spec['clip'])
        self.ids=torch.as_tensor(groups[clip],device=env.device)
        with np.load(path) as z:
            np.testing.assert_array_equal(z['joint_names'],names)
            t=z['time'];assert len(t)==301;np.testing.assert_allclose(t,np.arange(301)/200,atol=1e-12)
            assert abs(env.physics_dt-.005)<1e-10
            self.body=torch.as_tensor(z['body_joint_positions'],device=env.device,dtype=targets.dtype)
            self.velocity=torch.as_tensor(z['body_joint_velocities'],device=env.device,dtype=targets.dtype)
            self.commands=torch.as_tensor(z['finger_command_positions'],device=env.device,dtype=targets.dtype)
            self.initial=torch.as_tensor(z['physical_initial_qpos'],device=env.device,dtype=targets.dtype)
            roots=z['root_pose_wxyz'];roots=np.tile(roots,(301,1)) if roots.ndim==1 else roots
            assert roots.shape==(301,7)
            np.testing.assert_allclose(z['physical_initial_qpos'][:7],roots[0],atol=1e-9,rtol=0.)
            self.roots=torch.as_tensor(roots,device=env.device,dtype=targets.dtype)
            self.root_velocity=torch.as_tensor(z['root_velocity_world'] if 'root_velocity_world' in z else np.zeros((301,6)),device=env.device,dtype=targets.dtype)
            expected=torch.as_tensor(z['object_pose_wxyz'],device=env.device,dtype=targets.dtype)
        assert self.commands.shape==(8,301,14) and len(self.ids)==8
        np.testing.assert_allclose(env.motion_lib.get_motion_state(env.motion_ids,torch.zeros(env.num_envs,device=env.device))['object_poses'][self.ids].cpu(),np.tile(expected.cpu(),(8,1)),atol=1e-6)
        self.base_body=episode_joints[:,:29].clone();self.base_targets=targets.clone()
        self.initial_root=episode_root.clone();self.initial_root[self.ids]=self.roots[0]
        self.initial_root[self.ids,:3]+=env.scene.env_origins[self.ids]
        self.initial_joints=episode_joints.clone();self.initial_joints[self.ids]=self.initial[7:]
        self.base_body[self.ids]=self.body[-1];self.base_targets[self.ids]=self.commands[:,-1]
        self.spec=spec;self.base_root=episode_root.clone();self.origins=env.scene.env_origins

    def sample(self,seconds):
        i=int(np.clip(round(seconds*200),0,300))
        body=self.base_body.clone();velocity=torch.zeros_like(body);target=self.base_targets.clone()
        body[self.ids]=self.body[i];velocity[self.ids]=self.velocity[i];target[self.ids]=self.commands[:,i]
        return body,velocity,target

    def sample_root(self,seconds):
        i=int(np.clip(round(seconds*200),0,300));root=self.base_root.clone();velocity=torch.zeros((len(root),6),device=root.device,dtype=root.dtype)
        root[self.ids]=self.roots[i];root[self.ids,:3]+=self.origins[self.ids];velocity[self.ids]=self.root_velocity[i]
        return root,velocity
