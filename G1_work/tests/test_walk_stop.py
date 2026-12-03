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


class GaitSupervisionTest(unittest.TestCase):
    def test_cycle_requires_both_feet_to_lead(self):
        import numpy as np
        from training.gait_teacher import cycle_speeds
        t = np.arange(41) * .1
        alternate = .1 * np.sin(2 * np.pi * t)
        speed = np.full_like(t, .30)
        measured = cycle_speeds(alternate, speed, .1)
        self.assertGreater(np.isfinite(measured).sum(), 20)
        np.testing.assert_allclose(measured[np.isfinite(measured)], .30)
        self.assertFalse(np.isfinite(cycle_speeds(np.abs(alternate), speed, .1)).any())

    def test_external_action_supervision_only_updates_paired_rows(self):
        from types import SimpleNamespace
        from training.velocity_training import WalkStopLearner
        actor = MultiEncoderAE(3, 2, [TaskSpec("motion", 4, None), TaskSpec("velocity", 3, None)],
                               {"motion": .5, "velocity": .5}, hidden_dims=(8,), latent_dim=4,
                               latent_bc_weight=.1, history_length=2)
        actor.requires_grad_(False)
        actor.encoders["velocity"].requires_grad_(True)
        state = SimpleNamespace(teacher=True, actor=actor, gait_action_weight=.05, cfg=SimpleNamespace(horizon=32))
        start = TensorDict({"sensor_window": torch.randn(8, 2, 3), "velocity_target": torch.randn(8, 3),
                            "gait_target": torch.randn(8, 2), "gait_valid": torch.ones(8, dtype=torch.bool),
                            "gait_phase": torch.full((8,), 2)}, batch_size=[8])
        start["gait_valid"][-1] = False
        loss, logs = WalkStopLearner._start_loss(state, start)
        self.assertEqual(logs["gait_pairs_hold"], 1)
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.norm() > 0 for p in actor.encoders["velocity"].parameters()))
        self.assertTrue(all(p.grad is None for p in actor.decoder.parameters()))
        start["gait_target"][:6] += 100
        start["gait_target"][-1] += 100
        torch.testing.assert_close(WalkStopLearner._start_loss(state, start)[0], loss)
        start["gait_valid"].zero_()
        self.assertEqual(WalkStopLearner._start_loss(state, start)[0], 0.)
