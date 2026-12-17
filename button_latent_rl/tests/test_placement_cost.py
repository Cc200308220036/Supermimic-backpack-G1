import math
import unittest
import torch
from env.rewards import (
    calm_stand_bonus,
    calm_stand_cost,
    height_reward,
    placement_cost,
    support_cost,
)
from env.task_state import Stage


class PlacementTests(unittest.TestCase):
    def test_support_cost_distinguishes_slip_clearance_and_torso(self):
        feet = torch.zeros(5, 2)
        feet[1:3, 0] = 0.003
        loads = torch.full_like(feet, 180.0)
        loads[2, 0] = 0
        old = torch.full((5,), 0.01)
        new = old.clone()
        new[2] = 0.04
        before = torch.full((5, 4), 0.05)
        after = before.clone()
        after[3, 0] = 0.035
        up = torch.tensor([0.0, 0.0, 0.0, 0.0, 35.0]).deg2rad().cos()
        cost = support_cost(feet, loads, old, new, before, after, up, up)
        self.assertEqual(cost[0], 0)
        self.assertGreater(cost[1], 0)
        torch.testing.assert_close(cost[2], (new[2] - 0.012) * 650)
        self.assertGreater(cost[3], 0)
        self.assertGreater(cost[4], 0)
        previous_up = torch.ones_like(up)
        growing = support_cost(feet, loads, old, new, before, after, previous_up, up)
        torch.testing.assert_close((growing - cost)[:4], torch.zeros(4))
        self.assertAlmostEqual(
            (growing - cost)[4].item(),
            70 * torch.deg2rad(torch.tensor(13.0)).item(),
            places=4,
        )

    def test_height_and_contact(self):
        height = torch.tensor([0.4, 0.4, 0.4, 0.4, -0.3, -0.3, -0.3, 0.0])
        zero = torch.zeros_like(height)
        lateral = zero.clone()
        lateral[1] = 0.06
        inward = zero.clone()
        inward[2] = 0.022
        foot = torch.zeros(len(height), 2)
        foot[5:, 0] = 0.015
        loaded = torch.ones_like(foot, dtype=torch.bool)
        loaded[6, 0] = False
        wall = torch.zeros_like(height, dtype=torch.bool)
        wall[3] = True
        out = height_reward(
            height,
            torch.full_like(height, Stage.APPROACH),
            zero - 0.006,
            lateral,
            inward,
            zero + 0.01,
            foot,
            loaded,
            zero,
            wall,
        )
        self.assertEqual(out[0], 0)  # 对准键面、保持有效行程
        self.assertLess(out[1], 0)
        self.assertLess(out[2], 0)
        self.assertEqual(out[3], -32)
        self.assertGreater(out[4], 0)
        self.assertLess(out[5], out[4])
        self.assertEqual(out[6], out[4])
        self.assertEqual(out[7], 0)

    def test_peak_and_contact_events(self):
        old = torch.tensor([0.01, 0.04, 0.04, 0.04, 0.04])
        new = torch.tensor([0.04, 0.04, 0.04, 0.04, 0.04])
        fee = placement_cost(
            old,
            new,
            new,
            torch.tensor([0, 0, 1, 0, 0]),
            torch.tensor([0.04, 0.04, 0.04, 0.0, -0.025]),
        )
        self.assertAlmostEqual((fee[0] - fee[1]).item(), 240 * 0.025, places=5)
        self.assertAlmostEqual((fee[2] - fee[1]).item(), 8.0, places=5)
        self.assertGreater(fee[4], fee[3])
        self.assertGreater(fee[3], fee[1])

    def test_calm_stand_cost_stillness_and_envelope_weighting(self):
        n = 5
        z3 = torch.zeros(n, 3)
        z2 = torch.zeros(n, 2)
        z1 = torch.zeros(n)
        z15 = torch.zeros(n, 15)
        z32 = torch.zeros(n, 32)
        # 0: 完全静止；1: 静止段横摆 8cm；2: 伸手段横摆 8cm；3: 反向右扭 -15°；4: 大残差
        delta = z3.clone()
        delta[1, 1] = 0.08
        delta[2, 1] = 0.08
        yaw = z1.clone()
        yaw[3] = -math.radians(15.0)
        u = z32.clone()
        u[4] = 1.0
        env = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0])
        cost = calm_stand_cost(
            delta, z2, z3, z1, yaw, z1, z15, z15, z15, u, z32, env
        )
        self.assertAlmostEqual(cost[0].item(), 0.0, places=7)
        self.assertGreater(cost[1].item(), cost[2].item())
        self.assertGreater(cost[2].item(), 0.0)
        self.assertGreater(cost[3].item(), 0.0)
        self.assertGreater(cost[4].item(), 0.0)
        bonus = calm_stand_bonus(
            delta,
            z2,
            z3,
            z1,
            yaw,
            z1,
            u,
            torch.full((n,), Stage.APPROACH),
            env,
        )
        self.assertGreater(bonus[0].item(), bonus[1].item())
        self.assertGreater(bonus[0].item(), bonus[3].item())
        self.assertGreater(bonus[0].item(), bonus[4].item())
        # 验证躯干负偏航与直膝约束生效
        knees_bent = z15.clone()
        knees_bent[3, [3, 9]] = math.radians(20.0)
        cost_ty = calm_stand_cost(
            delta, z2, z3, z1, z1, z1, knees_bent, z15, z15, z32, z32, env, torso_yaw=yaw
        )
        self.assertGreater(cost_ty[3].item(), cost_ty[0].item())
        bonus_ty = calm_stand_bonus(
            delta,
            z2,
            z3,
            z1,
            z1,
            z1,
            z32,
            torch.full((n,), Stage.PUSH),
            env,
            torso_yaw=yaw,
            q_lower=knees_bent,
            q_lower_start=z15,
        )
        self.assertGreater(bonus_ty[0].item(), bonus_ty[3].item())
