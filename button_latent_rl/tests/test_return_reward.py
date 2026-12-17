import unittest
import torch

from env.rewards import return_reward
from env.task_state import Stage


class ReturnRewardTests(unittest.TestCase):
    def test_distance_progress_and_phase_events(self):
        stage = torch.tensor(
            [Stage.RETRACT] * 3 + [Stage.RETRACT, Stage.SETTLE, Stage.APPROACH]
        )
        previous = torch.tensor([0.55] * 3 + [0.11, 0.09, 0.55])
        distance = torch.tensor([0.50, 0.55, 0.60, 0.09, 0.09, 0.5])
        clear = torch.full_like(distance, 0.12)
        zero = torch.zeros_like(distance)
        entered = torch.tensor([False, False, False, True, False, False])
        complete = torch.tensor([False, False, False, False, True, False])
        value = return_reward(stage, previous, distance, clear, zero, entered, complete)
        self.assertGreater(value[0], 0)
        self.assertGreater(0, value[1])
        self.assertGreater(value[1], value[2])
        self.assertGreater(value[3], 4.0)
        self.assertAlmostEqual(value[4].item(), 20.0 - 0.02 * 4 * 0.09, places=5)
        self.assertEqual(value[5], 0.0)
