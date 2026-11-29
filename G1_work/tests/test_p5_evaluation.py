"""Check frame pairing and model selection in the fixed P5 evaluation."""

import json
import unittest

import numpy as np

from evaluation.evaluate_motion import PROTOCOL, anomaly_index, summarize, validate_reference_window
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

    def test_long_validation_can_pass_without_training_episodes(self):
        rules = dict(self.protocol["acceptance"], episode_counts={"train": 0, "validation": 1},
                     train_complete_min=0, validation_complete_min=1)
        row = dict(self.rows[0], split="validation")
        result = summarize([row], dict(self.protocol, acceptance=rules))
        self.assertTrue(result["acceptance_pass"])
        self.assertFalse(result["p5_pass"])

    def test_explicit_long_window_must_extend_past_the_last_action(self):
        clips = [{"frames": 1032, "fps": 50}]
        validate_reference_window(self.protocol, clips)
        protocol = dict(self.protocol, require_full_reference_window=True, episode_limit_s=20.64)
        with self.assertRaisesRegex(ValueError, "complete reference"):
            validate_reference_window(protocol, clips)
        validate_reference_window(dict(protocol, episode_limit_s=26.0), clips)
