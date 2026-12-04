"""按键交互的距离、模型观测历史与阶段连接检查。"""

import unittest
from unittest.mock import Mock
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from evaluation import click_wall_button as click
from evaluation import visual_wall_buttons as visual



class ClickControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.c, cls.rep, cls.refs, cls.n = visual.wall.setup(click.click_scene)
        cls.actors = click.load_click_actors(cls.c, cls.rep)

    def test_distance_input(self):
        self.assertEqual(click.valid_distance("2.5"), 2.5)
        for value in ("nan", "inf", "-1", ".2", "5"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                click.valid_distance(value)

    def test_each_model_uses_its_observation_history(self):
        for (_, actor), shape in zip(self.actors, ((10, 93), (1, 68), (10, 93)), strict=True):
            with self.subTest(shape=shape):
                self.c.session = actor
                d = visual.ready_pose(self.c, self.refs, click.START)
                driver = visual.wall.MotionDriver(self.c, self.rep)
                goal = self.refs["middle"].goal(0, visual.wall.rotation(d.qpos[3:7]))
                first = driver.action(d, goal)
                self.assertEqual(first.shape, (29,))
                self.assertTrue(np.isfinite(first).all())
                self.assertEqual(tuple(driver.history.shape), shape)
                if shape[0] > 1:
                    np.testing.assert_allclose(driver.history[0], driver.history[-1])
                    driver.action(d, goal)
                    np.testing.assert_allclose(driver.history[-1, -29:], first)
                    fresh = visual.wall.MotionDriver(self.c, self.rep)
                    fresh.action(d, goal)
                    np.testing.assert_array_equal(fresh.history[:, -29:], 0.0)

    def test_distance_and_weight_reset_preserve_button(self):
        camera = Mock()
        camera.read.return_value = (np.zeros((288, 384, 3), np.uint8), [])
        s = click.ClickSession(
            self.c,
            self.rep,
            self.refs,
            self.n,
            None,
            camera,
            self.actors,
            1.5,
        )
        window = click.NativeWindow(s)
        glfw = click.glfw
        s.select((0.05, 0.43))
        self.assertIn("7.6 万轮", s.label)
        s.start()
        self.assertEqual(s.state, "running")
        window.on_key(None, glfw.KEY_B, 0, glfw.PRESS, 0)
        self.assertIn("14 万轮", s.label)
        self.assertIsNone(s.task)
        self.assertEqual(s.data.time, 0.0)
        self.assertEqual(s.distance, 1.5)
        s.change_distance(0.3)
        for index in (2, 0):
            window.on_key(None, glfw.KEY_B, 0, glfw.PRESS, 0)
            self.assertIs(self.c.session, self.actors[index][1])
            self.assertAlmostEqual(click.WALL_X - s.data.qpos[0], 1.8)
            self.assertEqual(s.state, "ready")
            self.assertEqual(s.selection, (0.05, 0.43))

    def test_press_reference_starts_at_measured_joint_pose(self):
        reach = visual.Reach(self.c, self.refs["low"])
        d = visual.ready_pose(self.c, self.refs, click.START)
        d.qpos[self.c.qpos] += np.linspace(-0.02, 0.02, 29)
        reach.begin(d)
        goal = reach.goal(
            d, 0, np.array([0.28, 0, 0.43]), np.array([1.0, 0.0]), align_first=True
        )
        np.testing.assert_allclose(goal[:29], d.qpos[self.c.qpos], atol=1e-6)
        self.assertGreater(reach.stand_off, 0.25)
        self.assertGreater(float(reach.ref.pose[:, 2].min()), 0.45)


def load_tests(loader, suite, pattern):
    # 展示入口和训练测试使用不同的源码目录，独立进程保留各自的模块加载环境。
    if __name__ == "__main__":
        visual.wall.use_official_sources()
        return suite

    class OfficialMotionProcessTest(unittest.TestCase):
        def test_click_controls_with_official_sources(self):
            result = subprocess.run(
                [sys.executable, "-m", "tests.test_click_wall_button", "-v"],
                cwd=Path(__file__).resolve().parents[1],
                env={**os.environ, "MUJOCO_GL": "egl"},
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    return loader.loadTestsFromTestCase(OfficialMotionProcessTest)


if __name__ == "__main__":
    unittest.main()
