import unittest
import torch
from env.task_state import Stage, TaskState, below_fall_height, episode_end


class TaskStateTests(unittest.TestCase):
    def test_push_timeout_retracts_without_press_credit(self):
        task = TaskState(3, "cpu")
        task.stage[:] = Stage.PUSH
        task.hold[:] = 1
        zero = torch.zeros(3)
        trigger, _ = task.advance(
            zero,
            zero,
            zero,
            zero + 0.009,
            torch.tensor([False, True, False]),
            zero.bool(),
            zero,
            push_expired=torch.tensor([True, True, False]),
            push_load_met=torch.ones(3, dtype=torch.bool),
        )
        self.assertEqual(trigger.tolist(), [False, True, False])
        self.assertEqual(
            task.stage.tolist(), [Stage.RETRACT, Stage.RETRACT, Stage.PUSH]
        )

    def test_deep_squat_fall_height(self):
        limits = {"fall_height_m": 0.36, "deep_fall_height_m": 0.27}
        cases = [
            (0.294, -0.318, False),
            (0.27, -0.35, False),
            (0.269, -0.35, True),
            (0.294, -0.22, True),
            (0.36, 0.0, False),
            (0.359, 0.52, True),
        ]
        h, z, expected = zip(*cases)
        self.assertEqual(
            below_fall_height(torch.tensor(h), torch.tensor(z), limits).tolist(),
            list(expected),
        )
        self.assertEqual(
            [below_fall_height(a, b, limits) for a, b, _ in cases], list(expected)
        )

    def test_only_unfinished_timeout_bootstraps(self):
        elapsed = torch.tensor([50, 300, 300, 300, 299])
        success = torch.tensor([True, True, False, False, False])
        failed = torch.tensor([False, False, False, True, False])
        done, timeout = episode_end(elapsed, success, failed)
        self.assertEqual(done.tolist(), [True, True, True, True, False])
        self.assertEqual(timeout.tolist(), [False, False, True, False, False])

    def test_two_worlds_approach_press_release_and_settle(self):
        state = TaskState(2, "cpu")
        zero = torch.zeros(2)

        def step(stroke=0.0, contact=False, gap=0.12, stable=False, idle=0.0):
            return state.advance(
                torch.tensor([0.01, 0.2]),
                zero + gap,
                zero + idle,
                zero + stroke,
                torch.full((2,), contact),
                torch.full((2,), stable),
                zero,
            )

        for _ in range(5):
            step()
        self.assertEqual(state.stage.tolist(), [Stage.PUSH, Stage.APPROACH])
        step(0.008, True)
        trigger, _ = step(0.008, False)
        self.assertFalse(trigger.any())
        step(0.008, True)
        trigger, _ = step(0.008, True)
        self.assertEqual(trigger.tolist(), [True, False])
        self.assertEqual(state.stage[0], Stage.RETRACT)
        step(0.0, gap=0.11)
        self.assertEqual(state.stage[0], Stage.SETTLE)
        for _ in range(15):
            step(stable=True)
        step(stable=True, idle=0.11)
        self.assertEqual(state.hold[0], 0)
        for _ in range(29):
            _, success = step(stable=True)
            self.assertFalse(success.any())
        _, success = step(stable=True)
        self.assertEqual(success.tolist(), [True, False])
        state.reset([1])
        self.assertEqual(state.hold.tolist(), [30, 0])
