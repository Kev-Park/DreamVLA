"""Reward/observation separation without importing the Isaac application.

Execute the actual small methods with real Torch interpolation and control.
The base motion state is stubbed because it supplies unrelated body kinematics.
"""
import ast,sys,types
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
torch=pytest.importorskip('torch')
ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/'Training/source/isaaclab_tasks/isaaclab_tasks/utils/motion_lib/reconstruction.py'
ENV=ROOT/'Training/source/isaaclab_tasks/isaaclab_tasks/manager_based/interactive_motion_tracking/g1/reconstruction_env.py'
DIGIT=ROOT/'Training/scripts/reinforcement_learning/rsl_rl/vla_sonic/digit_control.py'


def definitions(path,names,scope):
    tree=ast.parse(path.read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)


def test_physical_reward_leaves_motor_observation_and_action_unchanged(monkeypatch):
    class Base:
        def get_motion_state(self,*args):return {}
    tree=ast.parse(LIB.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef));method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='get_motion_state');cls.body=[method]
    scope=dict(torch=torch,MotionLibBase=Base);exec(compile(ast.Module(body=[cls],type_ignores=[]),str(LIB),'exec'),scope)
    lib=scope['ReconstructionMotionLib'].__new__(scope['ReconstructionMotionLib']);lib._motion_lengths=torch.tensor([1.]);lib._motion_num_frames=torch.tensor([2]);lib._motion_dt=torch.tensor([1.]);lib.switch_idxs=torch.tensor([0.]);lib.release_idxs=torch.tensor([1.]);lib._calc_frame_blend=lambda *args:(torch.tensor([0]),torch.tensor([1]),torch.tensor([.25]))
    lib.finger_pos=torch.stack([torch.stack([torch.zeros(14),torch.ones(14)])]);lib.finger_physical_pos=lib.finger_pos+.7
    state=lib.get_motion_state(torch.tensor([0]),torch.tensor([.25]));torch.testing.assert_close(state['finger_pos'],torch.full((1,14),.25));torch.testing.assert_close(state['finger_physical_pos'],torch.full((1,14),.95))
    module=types.ModuleType('vla_sonic.digit_control');exec(compile(DIGIT.read_text(),str(DIGIT),'exec'),module.__dict__);monkeypatch.setitem(sys.modules,'vla_sonic.digit_control',module)
    robot=SimpleNamespace(data=SimpleNamespace(joint_pos=state['finger_physical_pos'].clone(),joint_vel=torch.zeros((1,14))))
    env=SimpleNamespace(scene={'robot':robot},motion_lib=lib);scope=dict(torch=torch,reference=lambda e:state,finger_ids=lambda e:torch.arange(14));definitions(ENV,['hand_reward','hand_state'],scope)
    torch.testing.assert_close(scope['hand_reward'](env),torch.ones(1));assert module.finger_tracking_reward(robot.data.joint_pos,state['finger_pos']).item()<.01
    torch.testing.assert_close(scope['hand_state'](env)[:,-14:],state['finger_pos'])
    command=module.closure_residual_targets(state['finger_pos'],torch.zeros((1,6)),torch.full((1,14),-2.),torch.full((1,14),2.));torch.testing.assert_close(command,state['finger_pos'])


def test_legacy_fallback_and_invalid_physical_channel():
    scope=dict(np=np);definitions(LIB,['finger_reference_channels'],scope);read=scope['finger_reference_channels'];source=dict(time=np.arange(3)/30,finger_joint_positions=np.zeros((3,14)))
    motor,physical=read(source);np.testing.assert_array_equal(motor,physical)
    for value in [np.zeros((2,14)),np.full((3,14),np.nan)]:
        with pytest.raises(ValueError):read(dict(source,finger_physical_joint_positions=value))
