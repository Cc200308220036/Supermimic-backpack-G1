import unittest
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import glfw
import mujoco
import numpy as np
import torch
from tensordict import TensorDict
from supermimic.models import MultiEncoderAE
from supermimic.tasks.task_spec import TaskSpec

from deploy.native_velocity import VelocityCommand, VelocitySession
from deploy.play_velocity import NativeWindow


class HistoryVelocityEncoderTest(unittest.TestCase):
    def make_actor(self):
        return MultiEncoderAE(3, 2, [TaskSpec("motion", 4, None), TaskSpec("velocity", 3, None)],
                              {"motion": .5, "velocity": .5}, 4, (8,), .1, 2,
                              velocity_history_encoder=True)

    def observations(self):
        return TensorDict({"history": torch.randn(4, 2, 3), "goal_motion": torch.randn(4, 4),
                           "goal_velocity": torch.randn(4, 3)}, batch_size=[4])

    def test_mixed_batch_matches_individual_task_routes(self):
        actor = self.make_actor().eval()
        obs = self.observations()
        expected = torch.cat([actor.forward_task("motion", obs["history"][:2], obs["goal_motion"][:2]),
                              actor.forward_task("velocity", obs["history"][2:], obs["goal_velocity"][2:])])
        torch.testing.assert_close(actor(obs), expected)

    def test_alignment_updates_velocity_encoder_only(self):
        actor = self.make_actor()
        obs = self.observations()
        obs["history"].requires_grad_(True)
        actor(obs)
        actor.auxiliary_loss().sum().backward()
        self.assertTrue(any(p.grad is not None and p.grad.norm() > 0 for p in actor.encoders["velocity"].parameters()))
        self.assertTrue(all(p.grad is None for p in [*actor.decoder.parameters(), *actor.encoders["motion"].parameters()]))
        self.assertIsNone(obs["history"].grad)


class VelocityCommandTest(unittest.TestCase):
    def test_keys_cover_requested_speed_and_directions(self):
        command = VelocityCommand()
        for _ in range(30):
            command.key(ord("W"))
        np.testing.assert_allclose(command.target, [2, 0, 0])
        for _ in range(40):
            command.key(ord("S"))
        np.testing.assert_allclose(command.target, [-1, 0, 0])
        command.key(ord(" "))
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
        self.assertLessEqual(command.target[1], .75)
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


class CameraControlsTest(unittest.TestCase):
    def make_view(self):
        camera = mujoco.MjvCamera()
        camera.distance = 3.6
        camera.azimuth = 45
        camera.elevation = -18
        camera.lookat[:] = [0, 0, .8]
        session = simple_controller()
        return SimpleNamespace(session=session, camera=camera,
                               scene=mujoco.MjvScene(session.model, maxgeom=10),
                               cursor=(10, 20), following=True)

    def test_scroll_changes_camera_distance(self):
        view = self.make_view()
        before = view.camera.distance
        NativeWindow.on_scroll(view, None, 0, 1)
        self.assertNotEqual(view.camera.distance, before)
        zoomed = view.camera.distance
        NativeWindow.on_scroll(view, None, 0, -1)
        self.assertLess((zoomed - before) * (view.camera.distance - zoomed), 0)
        self.assertGreater(view.camera.distance, 0)

    def test_drag_rotates_pans_and_zooms_camera(self):
        for button, shift in ((glfw.MOUSE_BUTTON_LEFT, False), (glfw.MOUSE_BUTTON_LEFT, True),
                              (glfw.MOUSE_BUTTON_RIGHT, False), (glfw.MOUSE_BUTTON_RIGHT, True),
                              (glfw.MOUSE_BUTTON_MIDDLE, False)):
            with self.subTest(button=button, shift=shift):
                view = self.make_view()
                lookat = view.camera.lookat.copy()
                angles = (view.camera.azimuth, view.camera.elevation)
                distance = view.camera.distance
                with patch('deploy.play_velocity.glfw.get_mouse_button',
                           side_effect=lambda window, key: glfw.PRESS if key == button else glfw.RELEASE), \
                     patch('deploy.play_velocity.glfw.get_key',
                           return_value=glfw.PRESS if shift else glfw.RELEASE), \
                     patch('deploy.play_velocity.glfw.get_window_size', return_value=(1920, 1080)):
                    NativeWindow.on_mouse(view, None, 110, 100)
                if button == glfw.MOUSE_BUTTON_LEFT:
                    self.assertNotEqual((view.camera.azimuth, view.camera.elevation), angles)
                elif button == glfw.MOUSE_BUTTON_RIGHT:
                    self.assertFalse(np.array_equal(view.camera.lookat, lookat))
                else:
                    self.assertNotEqual(view.camera.distance, distance)
                self.assertEqual(view.following, button != glfw.MOUSE_BUTTON_RIGHT)
                self.assertEqual(view.cursor, (110, 100))


class VelocitySessionTest(unittest.TestCase):
    def test_start_with_latest_and_cycle_all_three(self):
        first = simple_controller()
        second, latest = copy(first), copy(first)
        session = VelocitySession(first, None, second, latest, start_with_compare=True)
        self.assertIs(session.controller, latest)
        for expected in (first, second, latest):
            session.key(ord("W"))
            session.step()
            session.key(ord("B"))
            self.assertIs(session.controller, expected)
            self.assertEqual(session.data.time, 0)
            np.testing.assert_array_equal(session.command.target, 0)

    def test_switch_changes_actor_and_resets_state_history_and_command(self):
        controller = simple_controller()
        alternate = copy(controller)
        controller.checkpoint = Path("old")
        alternate.checkpoint = Path("new")
        alternate.velocity_action = lambda history, goal: np.ones(1)
        session = VelocitySession(controller, None, alternate)
        initial = session.history.copy()
        session.key(ord("W"))
        session.step()
        session.key(ord("P"))
        session.key(ord("B"))
        self.assertIs(session.controller, alternate)
        self.assertEqual(session.label, "2/2 · new")
        self.assertEqual(session.data.time, 0)
        self.assertFalse(session.paused)
        np.testing.assert_array_equal(session.history, initial)
        np.testing.assert_array_equal(session.command.current, 0)
        np.testing.assert_array_equal(session.command.target, 0)
        session.step()
        np.testing.assert_array_equal(session.data.ctrl, [1])
        session.key(ord("B"))
        self.assertIs(session.controller, controller)
        session.step()
        np.testing.assert_array_equal(session.data.ctrl, [0])

    def test_switch_displays_distinct_labels_for_same_checkpoint_name(self):
        first = simple_controller()
        first.checkpoint = Path("original")
        older, newer = copy(first), copy(first)
        older.checkpoint = Path("slow-walk-finetune/step-000250")
        newer.checkpoint = Path("retimed-transition-finetune/step-000250")
        session = VelocitySession(first, None, older, newer, start_with_compare=True,
                                  compare_labels=("步长修正", "变速匹配"))
        self.assertEqual(session.label, "3/3 · step-000250（变速匹配）")
        session.key(ord("B"))
        self.assertEqual(session.label, "1/3 · original")
        session.key(ord("B"))
        self.assertEqual(session.label, "2/3 · step-000250（步长修正）")

    def test_heading_coordinates_keep_linear_velocity_horizontal(self):
        controller = simple_controller()
        controller.velocity_coordinates = "heading_xy_world_yaw"
        session = VelocitySession(controller, None)
        yaw = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]
        pitch = [np.cos(np.pi / 12), 0, np.sin(np.pi / 12), 0]
        mujoco.mju_mulQuat(session.data.qpos[3:7], np.array(yaw), np.array(pitch))
        session.data.qvel[:6] = [0, 1, 0, 1, 0, 0]
        np.testing.assert_allclose(session.velocity(), [1, 0, -.5], atol=1e-12)
        np.testing.assert_allclose(session.command_frame()[:, 0], [0, 1, 0], atol=1e-12)
        controller.velocity_coordinates = "body"
        np.testing.assert_allclose(session.velocity(), [np.cos(np.pi / 6), 0, 0], atol=1e-12)

    def test_single_actor_switch_preserves_state(self):
        session = VelocitySession(simple_controller(), None)
        session.step()
        session.key(ord("B"))
        self.assertAlmostEqual(session.data.time, .02)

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
