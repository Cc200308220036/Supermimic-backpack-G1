from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from standing_handover_fixed import aligned_stand as aligned
from standing_handover_fixed.observe_robot import HERE, NAMES
from standing_handover_fixed.remote_control import MODEL_BUTTONS
from standing_handover_fixed.robot_standing import StandingPackage, StandingPlan


class AlignedStandTest(unittest.TestCase):
    def trial(self, *, align_only, check_pose_error=True):
        package = StandingPackage(HERE / "assets/standing.npz")
        trial = aligned.AlignedStand(
            package, HERE / "assets/standing_a076.npz", align_only=align_only,
            check_pose_error=check_pose_error,
        )
        base = np.eye(3)
        state = np.column_stack((trial.q, np.zeros((len(NAMES), 2)), np.ones(len(NAMES))))
        plan = StandingPlan(
            package, package.damping_frame(state), state, base,
            reference=trial.reference_for(base),
        )
        observer = SimpleNamespace(remote=lambda: (self.now, self.buttons, 0))
        trial.begin(plan, observer, 0)
        self.now = aligned.ALIGN_NS
        self.buttons = 0
        trial.update(state, base, np.zeros(3), self.now)
        trial.frame_written(aligned.HOLD, self.now)
        return trial, state, base

    def update(self, trial, state, base):
        with patch.object(aligned.runtime, "monotonic_ns", lambda: self.now):
            trial.update(state, base, np.zeros(3), self.now)

    def press_confirm(self, trial, state, base):
        self.buttons = 0
        self.update(trial, state, base)
        self.buttons = MODEL_BUTTONS
        self.now += 10_000_000
        self.update(trial, state, base)
        self.now += 500_000_000
        self.update(trial, state, base)

    def test_alignment_closes_without_model_after_one_second_of_hold(self):
        trial, state, base = self.trial(align_only=True)
        self.now += aligned.HOLD_NS
        self.press_confirm(trial, state, base)
        self.assertEqual(trial.phase, aligned.HOLD)
        frame = trial.command(state, base, np.zeros(3), self.now, infer=self.fail)
        ankle = NAMES.index("left_ankle_pitch_joint")
        self.assertEqual(frame[ankle, 2], 70)
        self.assertIsNone(trial.completion(4_999_999_999))
        self.assertIsNotNone(trial.completion(5_000_000_000))

    def test_model_requires_ready_pose_and_new_confirmation(self):
        trial, state, base = self.trial(align_only=False)
        self.now += aligned.HOLD_NS
        unaligned = state.copy()
        unaligned[0, 0] += 0.16
        self.press_confirm(trial, unaligned, base)
        self.assertEqual(trial.phase, aligned.HOLD)
        self.update(trial, state, base)
        self.assertEqual(trial.phase, aligned.HOLD)
        self.press_confirm(trial, state, base)
        self.assertEqual(trial.phase, aligned.MODEL)
        trial.frame_written(aligned.MODEL, self.now)
        self.assertIsNone(trial.completion(self.now + aligned.MODEL_NS - 1))
        self.assertIsNotNone(trial.completion(self.now + aligned.MODEL_NS))

    def test_pose_error_option_still_requires_settling_and_confirmation(self):
        trial, state, base = self.trial(align_only=False, check_pose_error=False)
        state[0, 0] += 0.19
        self.press_confirm(trial, state, base)
        self.assertEqual(trial.phase, aligned.HOLD)
        self.now += aligned.HOLD_NS
        state[0, 1] = 0.5
        self.press_confirm(trial, state, base)
        self.assertEqual(trial.phase, aligned.HOLD)
        state[0, 1] = 0.0
        self.update(trial, state, base)
        self.assertEqual(trial.phase, aligned.HOLD)
        self.press_confirm(trial, state, base)
        self.assertEqual(trial.phase, aligned.MODEL)
