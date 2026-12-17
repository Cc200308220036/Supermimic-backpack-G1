"""在相同的 A484 前推帧检查接触、异常受力和反馈丢失。"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "motion/G1_work"))
from button_deployment.reference_push import ReferencePush


class ContactTest(unittest.TestCase):
    def setUp(self):
        press = self.press = ReferencePush.__new__(ReferencePush)
        press.course = (93, 93, 121, 177, 191)
        press.align = 93
        press.last = press.force_end = 149
        press.approach_ticks = 4
        press.original_limit = .1
        press.threshold = 10.
        press.at_step = None
        press.approach_sample_seen = press.released = press.loading = False
        press.open = True
        press.contact_ticks = press.obstruction_ticks = press.tare_samples = 0
        press.filtered_force = press.tare = 0.
        press.force_confirm_ticks = 0
        press.tare_nm = np.zeros(7)
        press.estimator = SimpleNamespace(residual_nm=np.zeros(7), axial_map=np.eye(7)[0])
        press.error = np.zeros(3)
        press.approach_torque = np.zeros(7)

    def sample(self, force, gap=0.):
        self.press.take_sample(125, force, 1, hand_gap_m=gap)

    def test_contact_and_return(self):
        for _ in range(2):
            self.sample(3.)
        self.assertFalse(self.press.loading)
        self.sample(3.)
        self.assertTrue(self.press.target_force_active)
        self.sample(10.)
        self.assertFalse(self.press.released)
        self.sample(9.9)
        self.sample(10.)
        self.assertFalse(self.press.released)
        self.sample(10.)
        self.assertEqual(self.press.trigger_reason, "达到反力设定值")

    def test_tared_setpoint_and_release(self):
        self.press.threshold = 8.
        self.press.tare = 2.
        for _ in range(3):
            self.sample(5.)
        for _ in range(30):
            self.sample(9.99)
        self.assertTrue(self.press.loading)
        self.assertFalse(self.press.released)
        self.sample(10.)
        self.assertFalse(self.press.released)
        self.sample(10.)
        self.assertTrue(self.press.released)
        self.assertTrue(self.press.cancel_forward_velocity)
        self.assertEqual(self.press.trigger[2], 8.)
        self.sample(0.)
        self.assertTrue(self.press.released)
        self.assertEqual(self.press.trigger[2], 8.)

    def test_early_force(self):
        self.sample(10.)
        self.assertTrue(self.press.released)
        self.assertEqual(self.press.trigger_reason, "有效接触范围外遇阻")

    def test_spike_before_alignment(self):
        self.press.open = False
        self.sample(25., .08)
        self.assertTrue(self.press.released)
        self.assertEqual(self.press.trigger_reason, "原始反力过大")

    def test_off_axis(self):
        self.press.error[1] = .03
        self.sample(12.)
        self.assertTrue(self.press.released)
        self.assertFalse(self.press.loading)

    def test_palm_first(self):
        self.press.error[0] = -.004
        for _ in range(3):
            self.sample(3., -.005)
        self.assertFalse(self.press.loading)
        self.assertTrue(self.press.released)

    def test_missing_feedback(self):
        self.sample(1.)
        self.sample(None)
        self.assertEqual(self.press.trigger_reason, "力矩反馈不足")

    def test_missing_second_sample(self):
        for _ in range(3):
            self.sample(3.)
        self.sample(10.)
        self.sample(None)
        self.assertTrue(self.press.released)
        self.assertEqual(self.press.trigger_reason, "力矩反馈不足")

    def test_unreliable_projection(self):
        self.press.estimator.residual_nm[0] = 2.
        for _ in range(30):
            self.sample(2., .06)
        for _ in range(3):
            self.sample(5.)
        self.assertTrue(self.press.loading)
        self.press.estimator.axial_map *= 5.
        self.sample(19.)
        self.assertTrue(self.press.released)
        self.assertEqual(self.press.trigger_reason, "空载力矩投影超出估力范围")

    def test_air_bias(self):
        self.press.estimator.residual_nm[:2] = [4., 7.]
        for _ in range(30):
            self.sample(4., .06)
        self.assertAlmostEqual(self.press.tare, 4., places=2)
        expected = self.press.tare * 7. / 4.
        # 同一组空载力矩换到伸臂姿态后，投影到按键方向的偏差随之改变。
        self.press.estimator.axial_map = np.eye(7)[1]
        for _ in range(3):
            self.sample(7.)
        self.assertAlmostEqual(self.press.tare, expected)
        self.assertFalse(self.press.loading)


if __name__ == "__main__":
    unittest.main()
