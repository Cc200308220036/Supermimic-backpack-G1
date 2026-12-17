import unittest

import torch
import yaml

from env.arm_trajectory import ArmTrajectory
from env.button_env_cfg import ButtonEnv, CONFIGS
from env.task_state import Stage, TaskState
from env.wall_button_scene import hand_path_point


class ArmTrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.arm = ArmTrajectory("cpu")
        self.target = self.arm.targets.clone()
        self.normal = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        self.idle = torch.tensor([[0.12, -0.2, -0.25], [0.22, -0.1, -0.18]])

    def test_original_timing_and_cartesian_endpoints(self):
        refs = self.arm
        ages = refs.events[:, 0] - 1
        stage = torch.full((2,), Stage.APPROACH)
        q, done = refs.sample(self.target, stage, ages)
        torch.testing.assert_close(done, torch.ones(2))
        torch.testing.assert_close(q, refs.frames[torch.arange(2), refs.events[:, 0]])
        for target in (self.target, self.target + torch.tensor([0.0, 0.155, 0.0])):
            waypoint = refs.hand_target(
                target, stage, ages, done, self.idle, self.normal
            )
            torch.testing.assert_close(waypoint, target - 0.085 * self.normal)
        stage.fill_(Stage.PUSH)
        q, _ = refs.sample(
            self.target, stage, refs.events[:, 1] - refs.events[:, 0] - 1
        )
        torch.testing.assert_close(q, refs.frames[torch.arange(2), refs.events[:, 1]])
        stage.fill_(Stage.RETRACT)
        ages = refs.events[:, 3] - refs.events[:, 2] - 1
        _, phase = refs.sample(self.target, stage, ages)
        torch.testing.assert_close(
            refs.hand_target(self.target, stage, ages, phase, self.idle, self.normal),
            self.idle,
        )

    def test_wrist_rotation_preserves_lateral_waypoint(self):
        axis = torch.tensor([[-0.001, 1.0, 0.0], [0.001, 1.0, 0.0]])
        point = hand_path_point(
            torch.zeros_like(axis), axis, self.normal, 0.035, 0.041, 1.0
        )
        torch.testing.assert_close(point[:, 0], 0.035 + 0.041 * axis[:, 0].abs())
        torch.testing.assert_close(point[0, 1:], point[1, 1:])

    def test_close_wall_return_keeps_measured_hand_clear(self):
        ref = ArmTrajectory("cpu", whole_body=True)
        target = self.idle + self.normal * torch.tensor([[0.10], [0.30]])
        expected = self.idle.clone()
        expected[0] -= 0.025 * self.normal[0]
        for stage in (Stage.RETRACT, Stage.SETTLE):
            goal = ref.hand_target(
                target,
                torch.full((2,), stage),
                torch.zeros(2),
                torch.ones(2),
                self.idle,
                self.normal,
            )
            torch.testing.assert_close(goal, expected)

    def test_whole_body_uses_same_sample_for_both_arms_waist_and_legs(self):
        ref = ArmTrajectory("cpu", whole_body=True)
        stage = torch.tensor([Stage.APPROACH, Stage.PUSH])
        age = torch.stack((ref.events[0, 0], ref.events[1, 1] - ref.events[1, 0])) - 1
        pose, phase = ref.sample(ref.targets, stage, age)
        torch.testing.assert_close(phase, torch.ones_like(phase))
        torch.testing.assert_close(
            pose, ref.pose_frames[ref.level, ref.events[ref.level, [0, 1]]]
        )
        arms, _ = self.arm.sample(ref.targets, stage, age)
        torch.testing.assert_close(pose[:, 15:], arms)
        # 只改变第一台机器人的实测腰角，验证物理反馈逐环境运算。
        measured = pose.clone()
        measured[0, 12] -= 0.10
        zero = torch.zeros(2, 3)
        command = ref.command(
            pose,
            pose,
            pose,
            ref.targets,
            stage,
            phase,
            zero,
            torch.zeros(2, 7, 3),
            torch.zeros(2, 7),
            zero,
            torch.zeros(2, 14),
            zero,
            self.normal,
            measured,
        )
        self.assertGreater(command[0, 12], pose[0, 12])
        torch.testing.assert_close(command[1, :15], pose[1, :15])

    def test_command_steps_and_force_return(self):
        ref = self.arm
        stage = torch.tensor([Stage.PUSH, Stage.RETRACT])
        waypoint, phase = ref.sample(self.target, stage, torch.zeros(2))
        previous = torch.zeros(2, 29)
        raw = torch.ones(2, 29)
        integral = torch.zeros(2, 7)
        for desired in (raw * 10, -raw * 10, raw * 10):
            output = ref.command(
                desired,
                previous,
                waypoint,
                self.target,
                stage,
                phase,
                self.idle,
                torch.ones(2, 7, 3),
                integral,
                self.idle * 0,
                torch.zeros(2, 14),
                self.target - self.idle,
                self.normal,
            )
            torch.testing.assert_close(output[:, :15], desired[:, :15])
            self.assertTrue(
                ((output - previous)[:, 15:].abs() <= ref.step_size + 1e-6).all()
            )
            previous = output
        state = TaskState(2, "cpu")
        state.stage[:] = Stage.PUSH
        zero = torch.zeros(2)
        pressed, _ = state.advance(
            zero,
            zero,
            zero,
            None,
            None,
            zero.bool(),
            zero,
            force_return=torch.tensor([True, False]),
            trajectory_ready=zero.bool(),
        )
        self.assertEqual(pressed.tolist(), [True, False])

    def test_training_requires_travel_hold_and_load(self):
        state = TaskState(1, "cpu")
        state.stage[:] = Stage.PUSH
        zero = torch.zeros(1)
        for load, expected in [(True, False), (False, False), (True, True)]:
            pressed, _ = state.advance(
                zero,
                zero,
                zero,
                zero + 0.007,
                torch.ones(1, dtype=torch.bool),
                zero.bool(),
                zero,
                push_load_met=torch.tensor([load]),
            )
            self.assertEqual(pressed.item(), expected)

    @unittest.skipUnless(torch.cuda.is_available(), "需要可用的图形处理器")
    def test_batched_steps_keep_decoder_history_and_independent_reset(self):
        cfg = yaml.safe_load((CONFIGS / "train_curriculum.yaml").read_text())
        env = ButtonEnv(4, dict(cfg, timed_arms=True), "cuda:0")
        scene = env.scene
        previous = scene.data.ctrl[:, scene.ctrl].clone()
        env.step(torch.ones(4, 32, device=env.device))
        delta = scene.data.ctrl[:, scene.ctrl] - previous
        self.assertTrue((delta[:, 15:].abs() <= env.arms.step_size + 1e-5).all())
        raw = env.decoder.decoder_last_joint_action.clone()
        env.step(torch.zeros(4, 32, device=env.device))
        torch.testing.assert_close(env.decoder.history[:, -1, -29:], raw)
        before = env.arm_integral[1:].clone()
        env.reset(torch.tensor([0], device=env.device))
        torch.testing.assert_close(env.arm_integral[1:], before)
        self.assertEqual(env.arm_integral[0].abs().sum().item(), 0)

    def test_calm_stand_envelope_and_no_lower_pd(self):
        ref = ArmTrajectory("cpu", whole_body=True, calm_stand=True)
        self.assertTrue(ref.calm_stand)
        self.assertFalse(ref.whole_body)
        # 抬手静止段包络应为 0，残差权重仅为微幅稳脚基底 0.15；推按段为 1.0；回站归 0。
        app_quiet = ref.drive_fraction(
            torch.tensor([Stage.APPROACH, Stage.APPROACH]),
            torch.tensor([0.1, 0.1]),
            ref.targets,
        )
        torch.testing.assert_close(app_quiet, torch.full((2,), 0.15))
        push_df = ref.drive_fraction(
            torch.tensor([Stage.PUSH, Stage.PUSH]),
            torch.tensor([0.5, 0.5]),
            ref.targets,
        )
        torch.testing.assert_close(push_df, torch.ones(2))
        ret_end = ref.drive_fraction(
            torch.tensor([Stage.RETRACT, Stage.RETRACT]),
            torch.tensor([1.0, 1.0]),
            ref.targets,
        )
        torch.testing.assert_close(ret_end, torch.zeros(2))
        settle_df = ref.drive_fraction(
            torch.tensor([Stage.SETTLE, Stage.SETTLE]),
            torch.tensor([0.5, 0.5]),
            ref.targets,
        )
        torch.testing.assert_close(settle_df, torch.zeros(2))
        # 下肢输出保持解码器原值，不叠加外部腿腰 PD。
        stage = torch.tensor([Stage.APPROACH, Stage.PUSH])
        waypoint, phase = ref.sample(ref.targets, stage, torch.zeros(2))
        decoded = torch.linspace(-0.3, 0.3, 58).view(2, 29)
        output = ref.command(
            decoded,
            decoded,
            waypoint,
            ref.targets,
            stage,
            phase,
            torch.zeros(2, 3),
            torch.zeros(2, 7, 3),
            torch.zeros(2, 7),
            torch.zeros(2, 3),
            torch.zeros(2, 14),
            torch.zeros(2, 3),
            self.normal,
        )
        torch.testing.assert_close(output[:, :15], decoded[:, :15])

    @unittest.skipUnless(torch.cuda.is_available(), "需要可用的图形处理器")
    def test_calm_stand_env_goal_and_residual_limit(self):
        cfg = yaml.safe_load((CONFIGS / "train_curriculum.yaml").read_text())
        env = ButtonEnv(2, dict(cfg, timed_arms=True, calm_stand=True), "cuda:0")
        self.assertEqual(env.decoder.residual_limit, 1.5)
        self.assertAlmostEqual(env.decoder.alpha, 0.65)
        self.assertAlmostEqual(env.decoder.beta, 0.45)
        obs = env.observe()
        # calm_stand 下 goal[:3] 应直接等于真实目标，不含 approach_offset 偏移。
        torch.testing.assert_close(obs["goal"][:, :3], env.goal_local)
        expected_phase = env.arms.phase(env.goal_local, env.task.stage, env.task.age)
        torch.testing.assert_close(obs["goal"][:, 12], expected_phase)
        r, done, _, metrics = env.step(torch.zeros(2, 32, device=env.device))
        self.assertTrue(torch.isfinite(r).all())
        self.assertIn("u_norm_sum", metrics)
        self.assertIn("pelvis_abs_y_sum", metrics)

    def test_ref_anchor_monotonic_envelope_and_first_frame_alignment(self):
        from env.ref_anchor import RefAnchor

        anchor = RefAnchor("cpu")
        phases = torch.linspace(0.0, 1.0, 51)
        app_df = anchor.drive_fraction(torch.full((51,), Stage.APPROACH), phases)
        ret_df = anchor.drive_fraction(torch.full((51,), Stage.RETRACT), phases)
        # 抬手严格单调非降，收手严格单调非升，彻底杜绝回弹。
        self.assertTrue((app_df.diff() >= -1e-6).all())
        self.assertTrue((ret_df.diff() <= 1e-6).all())
        self.assertAlmostEqual(app_df[0].item(), 0.15, places=5)
        self.assertAlmostEqual(app_df[-1].item(), 1.0, places=5)
        self.assertAlmostEqual(ret_df[0].item(), 1.0, places=5)
        self.assertAlmostEqual(ret_df[-1].item(), 0.0, places=5)
        start_j = torch.linspace(-0.2, 0.2, 29)[None].repeat(2, 1)
        goal, ref_pose, R_delta = anchor.motion_goal(
            anchor.targets,
            torch.tensor([Stage.APPROACH, Stage.APPROACH]),
            torch.tensor([-1, -1]),
            torch.eye(3)[None].repeat(2, 1, 1),
            start_j,
        )
        self.assertEqual(goal.shape, (2, 640))
        torch.testing.assert_close(ref_pose, start_j, atol=1e-5, rtol=0)
        torch.testing.assert_close(
            R_delta, torch.eye(3)[None].repeat(2, 1, 1), atol=1e-5, rtol=0
        )

    @unittest.skipUnless(torch.cuda.is_available(), "需要可用的图形处理器")
    def test_ref_anchor_env_step_and_decoder_config(self):
        cfg = yaml.safe_load((CONFIGS / "train_curriculum.yaml").read_text())
        env = ButtonEnv(2, dict(cfg, timed_arms=True, ref_anchor=True), "cuda:0")
        self.assertEqual(env.decoder.residual_limit, 1.6)
        self.assertAlmostEqual(env.decoder.alpha, 0.55)
        self.assertAlmostEqual(env.decoder.beta, 0.25)
        r, done, _, _ = env.step(torch.zeros(2, 32, device=env.device))
        self.assertTrue(torch.isfinite(r).all())

    def test_ref_anchor_arc_length_progress_prevents_quiet_hip_drag(self):
        arms = ArmTrajectory("cpu", ref_anchor=True)
        # 静站期间（中位 phase<=0.75），即使目标偏向左侧 y=+0.20，手部目标也不应提前横拉进髋部。
        target = torch.tensor([[0.486, 0.20, 0.005]])
        idle = torch.tensor([[0.12, -0.24, -0.22]])
        normal = torch.tensor([[1.0, 0.0, 0.0]])
        quiet_age = torch.tensor([70])  # t=1.42s, phase~0.72
        quiet_phase = arms.phase(target, torch.tensor([Stage.APPROACH]), quiet_age)
        quiet_pt = arms.hand_target(
            target, torch.tensor([Stage.APPROACH]), quiet_age, quiet_phase, idle, normal
        )
        self.assertLess((quiet_pt - idle).norm().item(), 0.015)
        # 预按终点和收手终点严格对齐。
        pre_age = torch.tensor([int(arms.events[0, 0].item()) - 1])
        pre_phase = arms.phase(target, torch.tensor([Stage.APPROACH]), pre_age)
        pre_pt = arms.hand_target(
            target, torch.tensor([Stage.APPROACH]), pre_age, pre_phase, idle, normal
        )
        torch.testing.assert_close(pre_pt, target - 0.085 * normal, atol=1e-5, rtol=0)
        self.assertTrue((arms.approach_progress.diff(dim=1) >= -1e-6).all())
        self.assertTrue((arms.retract_progress.diff(dim=1) >= -1e-6).all())
