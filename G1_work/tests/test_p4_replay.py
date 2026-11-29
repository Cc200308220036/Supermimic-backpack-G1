"""Boundary checks against the actual upstream replay and goal helpers."""

import unittest
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from supermimic.envs.world_model_env import sample_start
from supermimic.learners.policy_learner import gae_returns
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.representations import goal_window_indices

from training.p4_runner import check_sample, count_legal_windows


class ReplayBounds(unittest.TestCase):
    def setUp(self):
        self.buffer = ReplayBuffer({
            "motion_time": FieldSpec(dtype=torch.long),
            "terminated": FieldSpec(dtype=torch.bool),
            "truncated": FieldSpec(dtype=torch.bool),
            "action": FieldSpec(dim=1),
            "prev_action": FieldSpec(dim=1),
            "sim_ctx": FieldSpec(dim=1),
            "actor_obs": FieldSpec(dim=1),
        }, 12, 1)

    def row(self, frame, timestamp, terminated=False, truncated=False, reset=False):
        self.buffer.insert(TensorDict({
            "motion_time": torch.tensor([frame]),
            "terminated": torch.tensor([terminated]),
            "truncated": torch.tensor([truncated]),
            "action": torch.tensor([[float(timestamp + 1)]]),
            "prev_action": torch.tensor([[0.0 if reset else float(timestamp)]]),
            "sim_ctx": torch.tensor([[1.0]]),
            "actor_obs": torch.tensor([[float(timestamp)]]),
        }, batch_size=[1]))

    def test_warmup_and_window_ending_on_reset(self):
        for t in range(7):
            self.row(t, t)
        self.assertEqual(count_legal_windows(self.buffer, 8), 0)
        with self.assertRaisesRegex(RuntimeError, "no valid sequences"):
            self.buffer.sample(8, 1)
        self.row(7, 7, truncated=True)
        self.assertEqual(count_legal_windows(self.buffer, 8), 1)
        batch = self.buffer.sample(8, 4)
        self.assertEqual(batch["action"].shape, (4, 8, 1))
        self.assertTrue(batch["truncated"][:, -1].all())
        self.assertEqual(batch["prev_action"][:, 1:].shape[1], 7)
        check_sample(batch, torch.tensor([8]))

    def test_wrap_with_failure_and_clip_end_cuts(self):
        for t in range(20):
            frame = t if t < 10 else 50 + t - 10 if t < 18 else t - 18
            self.row(frame, t, terminated=t == 9, truncated=t == 17, reset=t in {10, 18})
        self.assertEqual(self.buffer._step, 8)
        self.assertEqual(count_legal_windows(self.buffer, 8), 1)
        batch = self.buffer.sample(8, 16)
        check_sample(batch, torch.tensor([50, 58]))
        self.assertEqual(batch["motion_time"][0].tolist(), list(range(50, 58)))
        self.assertTrue(batch["truncated"][:, -1].all())
        with torch.random.fork_rng():
            torch.manual_seed(42)
            starts = sample_start(self.buffer, 10, 256)
        latest = starts["sensor_window"][:, -1, 0].long()
        self.assertEqual(set(latest.tolist()), set(range(8, 20)))
        first = torch.where(latest < 10, 8, torch.where(latest <= 17, 10, 18))
        original = latest[:, None] + torch.arange(-9, 1)
        torch.testing.assert_close(starts["pad_mask"], original < first[:, None])
        torch.testing.assert_close(
            starts["sensor_window"][..., 0], original.maximum(first[:, None]).float()
        )

    def test_goal_window_clamps_to_both_clip_ends(self):
        motion = SimpleNamespace(motion_ends=torch.tensor([8, 58]))
        expected = [[1, 6] + [7] * 8, [7] * 10, list(range(8, 58, 5)), [57] * 10]
        self.assertEqual(goal_window_indices(motion, torch.tensor([1, 7, 8, 57])).tolist(), expected)

    def test_critic_bootstrap_and_terminal_discount(self):
        values = torch.tensor([[1.0], [2.0], [3.0]])
        rewards = torch.tensor([[2.0], [3.0], [4.0]])
        done = torch.tensor([[0.5], [1.0], [0.0]])
        expected = torch.tensor([[3.125], [3.0], [8.5]])
        torch.testing.assert_close(gae_returns(values, torch.tensor([5.0]), rewards, done, 0.9, 0.5), expected)


if __name__ == "__main__":
    unittest.main()
