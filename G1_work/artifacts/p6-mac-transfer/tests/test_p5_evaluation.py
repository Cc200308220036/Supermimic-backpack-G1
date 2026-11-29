"""Check frame pairing and model selection in the fixed P5 evaluation."""

import json
import unittest

import numpy as np

from evaluation.evaluate_motion import PROTOCOL, anomaly_index, summarize
from evaluation.tracking_metrics import angle_between


class P5Acceptance(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads(PROTOCOL.read_text())
        self.rows = [
            {"clip_id": self.protocol["first_walk"] if i == 0 else str(i),
             "split": "train" if i < 37 else "validation",
             "category": "forward_walk", "complete": i < 30 or 37 <= i < 45,
             "pelvis_mean_m": 0.20, "joint_mae_rad": 0.35}
            for i in range(48)
        ]

    def test_exact_thresholds_pass(self):
        self.assertTrue(summarize(self.rows, self.protocol)["p5_pass"])
        self.assertFalse(summarize(self.rows[:37], self.protocol)["p5_pass"])
        self.assertFalse(summarize(self.rows[:1], self.protocol)["p5_pass"])

    def test_pilot_must_complete_within_error_bounds(self):
        self.rows[0]["joint_mae_rad"] = 0.3501
        self.assertFalse(summarize(self.rows, self.protocol)["pilot_pass"])
        self.rows[0].update(joint_mae_rad=0.35, complete=False)
        self.assertFalse(summarize(self.rows, self.protocol)["pilot_pass"])

    def test_orientation_error_detects_yaw_even_if_pitch_matches(self):
        yaw = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        np.testing.assert_allclose(angle_between(yaw, np.eye(3)), np.pi / 2)

    def test_anomalies_keep_failure_and_diagnostic_flags(self):
        row = dict(self.rows[0], complete=False, pelvis_mean_m=0.21,
                   termination="anchor_pos", backpack_contact_steps=2,
                   max_joint_saturation_fraction=0.0, max_joint_limit_excess_rad=0.0)
        result, = anomaly_index([row], self.protocol)
        self.assertEqual(result["flags"], ["incomplete", "pilot_pelvis_error", "backpack_contact"])
        self.assertEqual(result["termination"], "anchor_pos")
        self.assertEqual(result["episode"], f"episodes/{row['clip_id']}.json")
