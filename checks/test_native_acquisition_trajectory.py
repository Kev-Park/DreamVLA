"""Check bank provenance, initial physical pose and actuator trajectory separation."""
import json,hashlib,sys,importlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch


def fixture(tmp_path,monkeypatch):
 folder=Path(__file__).resolve().parents[1]/'cluster/motion_pipeline';monkeypatch.syspath_prepend(str(folder))
 cls=importlib.import_module('native_grip_acquisition').AcquisitionTrajectory
 names=[f'joint{j}' for j in range(43)];time=np.arange(301)/200
 body=np.tile(np.linspace(0,.2,301)[:,None],(1,29));command=np.zeros((8,301,14))
 for j in range(8):command[j]=(-.1+.5*np.clip((time-j*.02)/(1.3-j*.02),0,1))[:,None]
 root=np.array([1.,2.,3.,1.,0.,0.,0.]);obj=np.array([0.,0.,1.,1.,0.,0.,0.]);initial=np.r_[root,np.zeros(29),np.full(14,-.1)]
 path=tmp_path/'bank.npz';np.savez(path,time=time,body_joint_positions=body,body_joint_velocities=np.gradient(body,time,axis=0),finger_command_positions=command,physical_initial_qpos=initial,root_pose_wxyz=root,object_pose_wxyz=obj,joint_names=np.array(names))
 motion_ids=torch.arange(48)%6;groups=[np.flatnonzero(motion_ids.numpy()==j) for j in range(6)]
 lib=SimpleNamespace(manifest={'clips':[{'clip':f'clip{j:02}'} for j in range(1,7)]},get_motion_state=lambda *a:{'object_poses':torch.tensor(np.tile(obj,(48,1)),dtype=torch.float32)})
 env=SimpleNamespace(device='cpu',physics_dt=.005,num_envs=48,motion_lib=lib,motion_ids=motion_ids,scene=SimpleNamespace(env_origins=torch.arange(48)[:,None]*torch.tensor([[12.,0.,0.]])))
 spec=dict(clip='clip05',path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
 return cls,spec,env,groups,names


def test_open_initial_pose_and_command_path_are_separate(tmp_path,monkeypatch):
 cls,spec,env,groups,names=fixture(tmp_path,monkeypatch)
 out=cls(spec,env,groups,torch.zeros((48,7)),torch.zeros((48,43)),torch.zeros((48,14)),names)
 chosen=groups[4];others=np.setdiff1d(np.arange(48),chosen)
 torch.testing.assert_close(out.initial_joints[chosen,29:],torch.full((8,14),-.1))
 torch.testing.assert_close(out.initial_joints[others],torch.zeros((40,43)))
 torch.testing.assert_close(out.initial_root[chosen,:3],torch.tensor([[1.,2.,3.]])+env.scene.env_origins[chosen])
 begin=out.sample(0.);middle=out.sample(.6);end=out.sample(2.)
 torch.testing.assert_close(begin[2][chosen],torch.full((8,14),-.1))
 torch.testing.assert_close(end[2][chosen],torch.full((8,14),.4))
 assert middle[2][chosen,0].unique().numel()==8
 torch.testing.assert_close(end[0][chosen],torch.full((8,29),.2))
 torch.testing.assert_close(end[0][others],torch.zeros((40,29)))


def test_changed_bank_rejected_before_reading_or_allocating_simulation(tmp_path,monkeypatch):
 cls,spec,env,groups,names=fixture(tmp_path,monkeypatch);Path(spec['path']).write_bytes(b'corrupt')
 with pytest.raises(AssertionError):cls(spec,env,groups,torch.zeros((48,7)),torch.zeros((48,43)),torch.zeros((48,14)),names)


def test_prescribed_wrist_pair_root_path_keeps_world_origin_explicit(tmp_path,monkeypatch):
 cls,spec,env,groups,names=fixture(tmp_path,monkeypatch);path=Path(spec['path'])
 with np.load(path) as z:data={k:z[k].copy() for k in z.files}
 roots=np.tile(data['root_pose_wxyz'],(301,1));roots[:,2]+=.1*(1-data['time']/1.5)
 data['root_pose_wxyz']=roots;data['physical_initial_qpos'][:7]=roots[0]
 data['root_velocity_world']=np.zeros((301,6));data['root_velocity_world'][:,2]=-.1/1.5
 np.savez(path,**data);spec['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
 out=cls(spec,env,groups,torch.zeros((48,7)),torch.zeros((48,43)),torch.zeros((48,14)),names)
 chosen=groups[4];others=np.setdiff1d(np.arange(48),chosen);root,velocity=out.sample_root(.75)
 torch.testing.assert_close(root[chosen,:3],env.scene.env_origins[chosen]+torch.tensor([[1.,2.,3.05]]))
 torch.testing.assert_close(velocity[chosen,2],torch.full((8,),-.1/1.5))
 torch.testing.assert_close(root[others],torch.zeros((40,7)))
 torch.testing.assert_close(out.initial_root[chosen,2],torch.full((8,),3.1))
