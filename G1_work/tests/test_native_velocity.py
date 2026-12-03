import unittest
from types import SimpleNamespace

import mujoco
import numpy as np

from deploy.native_velocity import VelocityCommand, VelocitySession


class VelocityCommandTest(unittest.TestCase):
    def test_keys_cover_requested_speed_and_directions(self):
        command = VelocityCommand()
        for _ in range(30):
            command.key(ord("W"))
        np.testing.assert_allclose(command.target, [2, 0, 0])
        for _ in range(40):
            command.key(ord("S"))
        np.testing.assert_allclose(command.target, 0)
        command.key(ord("A"))
        command.key(ord("Q"))
        np.testing.assert_allclose(command.target, [0, .1, .1])
        command.key(ord("Z"))
        np.testing.assert_allclose(command.target, 0)
        command.key(ord("D"))
        command.key(ord("E"))
        np.testing.assert_allclose(command.target, [0, -.1, -.1])
        command.key(290)

    def test_limit_combined_speed_and_validate_input(self):
        command = VelocityCommand()
        command.set_target([10, 10, 10])
        self.assertAlmostEqual(np.linalg.norm(command.target[:2]), 2)
        self.assertLessEqual(command.target[1], .5)
        self.assertEqual(command.target[2], 1)
        for value in ([0, float("nan"), 0], [1, 2], [0, 0, float("inf")]):
            with self.assertRaises(ValueError):
                command.set_target(value)

    def test_ramp_and_stop_preserve_continuity(self):
        command = VelocityCommand()
        command.set_target([2, 0, 1])
        for _ in range(100):
            before = command.current.copy()
            command.advance(.02)
            self.assertLessEqual(np.linalg.norm(command.current[:2] - before[:2]), .020000001)
            self.assertLessEqual(abs(command.current[2] - before[2]), .030000001)
        np.testing.assert_allclose(command.current, [2, 0, 1])
        command.key(ord(" "))
        np.testing.assert_allclose(command.current, [2, 0, 1])
        for _ in range(101):
            command.advance(.02)
        np.testing.assert_allclose(command.current, 0, atol=1e-12)


def simple_controller():
    model = mujoco.MjModel.from_xml_string('''
      <mujoco><option timestep="0.005"/><worldbody>
        <body name="robot/torso_link" pos="0 0 1"><freejoint/>
          <geom type="sphere" size="0.1" mass="1"/>
          <body pos="0 0 -.2"><joint name="hinge"/>
            <geom type="sphere" size="0.05" mass="0.1"/>
          </body>
        </body></worldbody><actuator><position joint="hinge" kp="10"/></actuator>
      </mujoco>''')
    return SimpleNamespace(
        model=model, layout={"policy_dt_s": .02, "decimation": 4, "history_length": 10},
        reset=lambda reference: mujoco.MjData(model), ctrl=np.array([0]),
        offset=np.zeros(1), scale=np.ones(1), bias=np.zeros(1),
        sensor=lambda data, base, action: np.r_[data.qpos, data.qvel, action].astype(np.float32),
        velocity_action=lambda history, goal: np.zeros(1),
    )


class VelocitySessionTest(unittest.TestCase):
    def test_pause_reset_and_history(self):
        session = VelocitySession(simple_controller(), None)
        initial = session.history.copy()
        session.key(ord("W"))
        session.step()
        self.assertAlmostEqual(session.data.time, .02)
        self.assertFalse(np.array_equal(initial[-1], session.history[-1]))
        session.key(ord("P"))
        paused = session.history.copy()
        self.assertFalse(session.step())
        self.assertAlmostEqual(session.data.time, .02)
        np.testing.assert_array_equal(paused, session.history)
        session.key(ord("R"))
        self.assertFalse(session.paused)
        self.assertEqual(session.data.time, 0)
        np.testing.assert_array_equal(session.history, initial)
        np.testing.assert_array_equal(session.command.current, 0)
        np.testing.assert_array_equal(session.command.target, 0)

    def test_failed_action_pauses_before_physics(self):
        controller = simple_controller()
        controller.velocity_action = lambda history, goal: np.array([np.nan])
        session = VelocitySession(controller, None)
        session.step()
        self.assertTrue(session.failure)
        self.assertTrue(session.paused)
        self.assertEqual(session.data.time, 0)
        session.key(ord("P"))
        self.assertTrue(session.paused)

    def test_fall_pauses_until_reset(self):
        session = VelocitySession(simple_controller(), None)
        session.data.qpos[2] = .3
        session.step()
        self.assertTrue(session.failure)
        self.assertTrue(session.paused)
        session.key(ord("R"))
        self.assertEqual(session.failure, "")
        self.assertFalse(session.paused)


if __name__ == "__main__":
    unittest.main()
