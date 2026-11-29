import unittest

import torch
from tensordict import TensorDict
from supermimic.models import MultiEncoderAE, build_mlp
from supermimic.tasks.task_spec import TaskSpec
from training.velocity_command import velocity_terms, walk_stop
from training.velocity_training import TaskValues


class WalkStopTest(unittest.TestCase):
    def test_control_steps_and_continuation(self):
        plan = torch.tensor([[2., 2., 3., 2., 2., .30]])
        ticks = torch.arange(14)
        goal, phase = walk_stop(ticks, plan.expand(len(ticks), -1))
        torch.testing.assert_close(goal[:, 0], torch.tensor([0, 0, .15, .30, .30, .30, .30, .15, 0, 0, 0, .15, .30, .30]))
        self.assertEqual(phase.tolist(), [0, 0, 1, 1, 2, 2, 2, 3, 4, 4, 4, 1, 1, 2])
        self.assertFalse(goal[:, 1:].any())
        for start in (0, 1, 5, 6, 7, 8, 10):
            replay, _ = walk_stop(start + torch.arange(3), plan.expand(3, -1))
            torch.testing.assert_close(replay, goal[start:start + 3], atol=0, rtol=0)
        plan[:, -1] = 0
        self.assertFalse(walk_stop(ticks, plan.expand(len(ticks), -1))[0].any())

    def test_target_and_stability_costs(self):
        velocity = torch.tensor([[0., 0.], [.2, .2], [.2, 0.]])
        command = torch.tensor([[0., 0., 0.], [.2, 0., 0.], [.2, 0., 0.]])
        zeros = torch.zeros(3, 2)
        terms = velocity_terms(velocity, torch.tensor([0., 0., 1.]), torch.tensor([[0., 0.], [1., 2.], [0., 0.]]),
                               zeros, torch.tensor([[-1., 1.], [-1., 1.]]), zeros, zeros, command)
        torch.testing.assert_close(terms[:, 0], torch.tensor([2., 2 * torch.exp(torch.tensor(-1.)).item(), 2.]))
        torch.testing.assert_close(terms[:, -1], torch.tensor([.5, 0, 0]))
        torch.testing.assert_close(terms[:, 1:3], torch.tensor([[0., 0.], [0., -.25], [-.05, 0.]]))

    def test_speed_value_ignores_reference_goal_and_fits_only_its_head(self):
        values = TaskValues(build_mlp(4, (8, 4), 1), speed_input=5, device="cpu")
        obs = torch.randn(2, 10)
        obs[:, -1] = torch.tensor([0., 1.])
        torch.testing.assert_close(values(obs[:1]), values.motion(obs[:1, :4]))
        optimizer = torch.optim.SGD(values.velocity.parameters(), lr=.1)
        (values(obs)[1] - 1).square().backward()
        optimizer.step()
        expected = values(obs)
        obs[1, :4] += 10
        obs[0, 4:-1] -= 10
        torch.testing.assert_close(values(obs), expected, atol=0, rtol=0)
        self.assertGreater(expected[1].item(), 0)

    def test_only_reference_speed_aligns(self):
        actor = MultiEncoderAE(3, 2, [TaskSpec("motion", 4, None), TaskSpec("velocity", 3, None)],
                               {"motion": .5, "velocity": .5}, hidden_dims=(8,), latent_dim=4, latent_bc_weight=.1, history_length=2)
        inputs = TensorDict({"history": torch.rand(4, 2, 3), "goal_motion": torch.rand(4, 4),
                             "goal_velocity": torch.rand(4, 3), "align_reference": torch.tensor([0, 0, 1, 0]).bool()},
                            batch_size=[4], device="cpu")
        actor(inputs)
        loss = actor.auxiliary_loss()
        self.assertEqual(loss.nonzero().flatten().tolist(), [2])
        loss.sum().backward()
        self.assertTrue(any(p.grad is not None and p.grad.norm() > 0 for p in actor.encoders["velocity"].parameters()))
        self.assertTrue(all(p.grad is None for p in [*actor.decoder.parameters(), *actor.encoders["motion"].parameters()]))
