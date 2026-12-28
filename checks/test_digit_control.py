import importlib.util
import unittest

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch
    from Training.scripts.reinforcement_learning.rsl_rl.vla_sonic.digit_control import (
        closure_residual_targets, finger_tracking_reward, DIGIT_GROUPS)


@unittest.skipUnless(TORCH, "torch is required")
class DigitControlTests(unittest.TestCase):
    def setUp(self):
        self.ref = torch.zeros(3,14)
        self.lo = torch.full_like(self.ref,-2.)
        self.hi = torch.full_like(self.ref,2.)

    def test_zero_mean_preserves_the_full_reference_pose(self):
        self.ref = torch.linspace(-1.,1.,42).reshape(3,14)
        out = closure_residual_targets(self.ref,torch.zeros(3,6),self.lo,self.hi)
        torch.testing.assert_close(out,self.ref,rtol=0,atol=0)

    def test_each_command_moves_only_its_digit_and_preserves_opposition(self):
        for i, group in enumerate(DIGIT_GROUPS):
            z=torch.zeros(3,6)
            z[:,i]=1.
            out=closure_residual_targets(self.ref,z,self.lo,self.hi)
            changed=set(torch.nonzero(out[0]).flatten().tolist())
            self.assertEqual(changed,set(group[1:] if i%3==0 else group))
        z=torch.ones(3,6)
        out=closure_residual_targets(self.ref,z,self.lo,self.hi)
        torch.testing.assert_close(out[:,:7],-out[:,7:])

    def test_joint_limits_bound_even_large_policy_outputs(self):
        out=closure_residual_targets(self.ref,torch.full((3,6),100.),self.lo*.01,self.hi*.01)
        self.assertLessEqual(float(out.abs().max()),.020001)

    def test_hand_reward_budget_does_not_grow_with_digit_count(self):
        good=finger_tracking_reward(self.ref,self.ref)
        torch.testing.assert_close(good,torch.ones(3))
        actual=self.ref.clone()
        actual[:,0]=1.
        value=finger_tracking_reward(actual,self.ref)
        self.assertTrue(bool(((value>=5/6)&(value<=1.)).all()))
        bad=finger_tracking_reward(torch.ones(3,14),self.ref)
        self.assertTrue(bool((bad<value).all()))

    def test_soft_tracking_allows_finite_deviation(self):
        actual=torch.full((3,14),.1)
        value=finger_tracking_reward(actual,self.ref)
        self.assertTrue(bool(((value>0)&(value<1)).all()))

    def test_zero_initialized_actor_has_zero_body_and_digit_means(self):
        from tensordict import TensorDict
        from vla_sonic.adapter_actor_critic import AdapterActorCritic
        obs=TensorDict({"policy":torch.randn(3,788)},batch_size=[3])
        policy=AdapterActorCritic(obs,{"policy":["policy"],"critic":["policy"]},70,
                                 actor_hidden_dims=[256,128],critic_hidden_dims=[512,256,256])
        out=policy.act_inference(obs)
        torch.testing.assert_close(out,torch.zeros(3,70),rtol=0,atol=0)
