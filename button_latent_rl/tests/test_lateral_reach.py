import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.lateral_reach import LateralReach, NativeTrial, heading_axes
from scripts.record_demo import CONTROL_PERIOD_S, FPS

WEIGHTS = Path(__file__).resolve().parents[1] / "runs/support-13270/iteration-14500.pt"


@unittest.skipUnless(WEIGHTS.is_file(), "需要第 14500 轮按键权重")
class LateralReachTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.trial = NativeTrial(WEIGHTS, firm_stop=True)
        cls.approach = LateralReach(cls.trial)

    def test_in_range_uses_existing_press(self):
        point = [0.4, -0.07, 0.522]
        direct = self.trial.run(point, "force")
        optional = self.approach.run(point)
        self.assertFalse(optional.pop("repositioned"))
        self.assertEqual(direct, optional)

    def test_world_button_and_clock_across_handoff(self):
        point = [0.38, -0.75, 0.44]
        target_body = self.trial.model.body("button_frame").mocapid.item()
        face = self.trial.pose[:3] + point
        frames = 0
        pose_at_handoff = None
        first_data = None

        def observe(data, time_s, stage, *_):
            nonlocal frames, pose_at_handoff, first_data
            if first_data is None:
                first_data = data
            self.assertIs(first_data, data)
            frames += 1
            self.assertAlmostEqual(data.time, time_s, places=8)
            np.testing.assert_allclose(
                data.mocap_pos[target_body], face, rtol=0, atol=1e-12
            )
            if isinstance(stage, str):
                axes, _ = heading_axes(self.trial.sensor(data)[1])
                pose_at_handoff = axes @ (face - data.qpos[:3])

        result = self.approach.run(point, observe)
        self.assertTrue(result["success"])
        np.testing.assert_allclose(result["button_world_m"], face, rtol=0, atol=1e-12)
        self.assertGreaterEqual(result["stable_s"], 0.4)
        self.assertLess(result["pelvis_delta_m"][1], -0.30)
        np.testing.assert_allclose(
            result["target_at_handoff_m"], pose_at_handoff, rtol=0, atol=1e-12
        )
        self.assertAlmostEqual(frames * CONTROL_PERIOD_S, result["end_s"])
        self.assertAlmostEqual(frames / FPS, result["end_s"])
