import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from button_deployment import live_planner
from button_deployment.__main__ import BUNDLE, HIGH_A480, LIMITS
from standing_handover_fixed import a483, robot_runtime as runtime


def yaw_matrix(deg):
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class LiveCommandParserTest(unittest.TestCase):
    def test_parse_absolute_delta_same_and_meta_commands(self):
        self.assertIsNone(live_planner.parse_live_command("   "))
        self.assertEqual(live_planner.parse_live_command("help"), ("help", None, None))
        self.assertEqual(live_planner.parse_live_command("status"), ("status", None, None))
        self.assertEqual(live_planner.parse_live_command("reanchor"), ("reanchor", None, None))

        kind, coords, mode = live_planner.parse_live_command("0.430 -0.060 0.550")
        self.assertEqual((kind, mode), ("target", "absolute"))
        np.testing.assert_allclose(coords, (0.43, -0.06, 0.55))

        kind, coords, mode = live_planner.parse_live_command("[0.430, -0.060, 0.550]")
        self.assertEqual((kind, mode), ("target", "absolute"))
        np.testing.assert_allclose(coords, (0.43, -0.06, 0.55))

        with self.assertRaises(ValueError):
            live_planner.parse_live_command("same", last_target=None)
        with self.assertRaises(ValueError):
            live_planner.parse_live_command("d 0.05 0 0", last_target=None)
        with self.assertRaises(ValueError):
            live_planner.parse_live_command("dx 0.05", last_target=None)

        kind, coords, mode = live_planner.parse_live_command("d 0.05 -0.01 0.02", last_target=(0.43, -0.06, 0.55))
        self.assertEqual((kind, mode), ("target", "delta"))
        np.testing.assert_allclose(coords, (0.48, -0.07, 0.57))

        kind, coords, mode = live_planner.parse_live_command("dx 0.05", last_target=(0.43, -0.06, 0.55))
        self.assertEqual((kind, mode), ("target", "delta"))
        np.testing.assert_allclose(coords, (0.48, -0.06, 0.55))

        kind, coords, mode = live_planner.parse_live_command("same", last_target=(0.48, -0.06, 0.55))
        self.assertEqual((kind, mode), ("target", "same"))
        np.testing.assert_allclose(coords, (0.48, -0.06, 0.55))

        with self.assertRaises(ValueError):
            live_planner.parse_live_command("0.43 nan 0.55")
        with self.assertRaises(ValueError):
            live_planner.parse_live_command("0.43 -0.06")


class LiveTrialStateMachineTest(unittest.TestCase):
    def _make_trial(self, *, repeat=True):
        n = len(a483.NAMES)
        q = np.zeros(n)
        base0 = np.eye(3)
        joints = np.zeros((3, 2 * n))
        orientations = np.stack([base0, base0, base0])

        def heading_for(base):
            angle = np.arctan2(base[1, 0], base[0, 0])
            c, s = np.cos(angle), np.sin(angle)
            return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

        clip = SimpleNamespace(
            original_joints=joints.copy(),
            joints=joints.copy(),
            orientations=orientations,
            heading_for=heading_for,
            q=q,
            rotation=base0,
        )
        package = SimpleNamespace(
            dt=0.02,
            transfer_steps=5,
            motor=SimpleNamespace(),
            geometry=SimpleNamespace(
                foot_poses=lambda _q, _b: [(np.zeros(3), _b), (_b @ np.array([0.0, -0.2, 0.0]), _b)]
            ),
        )
        plan = SimpleNamespace(
            reference=a483.StandingReference(q, base0),
            original=np.zeros((n, 6)),
            control=SimpleNamespace(record_position_target=lambda _p: None),
            anchor=np.zeros(3),
        )
        clock = SimpleNamespace(now=0, buttons=0)
        observer = SimpleNamespace(remote=lambda: (clock.now, clock.buttons, False))
        trial = a483.A483Trial(package, clip, repeat=repeat, live_target=True)
        trial.begin(plan, observer, 0)
        return trial, clip, plan, clock

    def test_landing_and_ready_anchor_realign_heading_and_gate_r1x(self):
        trial, clip, plan, clock = self._make_trial(repeat=True)
        n = len(a483.NAMES)
        state = np.zeros((n, 4))
        feet = np.zeros(3)
        model_btn = a483.MODEL_BUTTONS
        slack_btn = a483.remote_pair("Y").buttons
        play_btn = a483.remote_pair("X").buttons

        def tick(ms, *, base, buttons=0):
            clock.now = ms * 1_000_000
            clock.buttons = buttons
            trial.update(state, base, np.zeros(3), clock.now, foot_separation=feet)
            if trial.phase == a483.PLAY:
                trial.target_written(trial.phase, trial.step, clock.now)

        landed_base = yaw_matrix(10.0)
        ready_base = yaw_matrix(12.5)

        with patch.object(runtime, "monotonic_ns", lambda: clock.now):
            # 1) 落地到 FEET_READY，按 R1+A 接入模型时应按真实落地 yaw (+10°) 对齐参考。
            trial.phase = a483.FEET_READY
            trial.pose_stable_ns = 0
            trial.hold_written_ns = 0
            tick(2500, base=landed_base, buttons=0)
            tick(2520, base=landed_base, buttons=model_btn)
            tick(3020, base=landed_base, buttons=model_btn)
            self.assertEqual(trial.phase, a483.HANDOVER)
            yaw_after_r1a = np.rad2deg(np.arctan2(clip.aligned[0, 1, 0], clip.aligned[0, 0, 0]))
            self.assertAlmostEqual(yaw_after_r1a, 10.0, places=5)

            # 2) 进入 WAIT_SLACK -> 先见松键，再按 R1+Y -> 站稳 3 秒进入 READY 时应以 +12.5° 锁定统一锚定。
            tick(3200, base=ready_base, buttons=0)
            self.assertEqual(trial.phase, a483.WAIT_SLACK)
            tick(3220, base=ready_base, buttons=0)
            tick(3240, base=ready_base, buttons=slack_btn)
            tick(3740, base=ready_base, buttons=slack_btn)
            self.assertEqual(trial.phase, a483.STAND)
            tick(3760, base=ready_base, buttons=0)
            tick(6760, base=ready_base, buttons=0)
            self.assertEqual(trial.phase, a483.READY)
            self.assertEqual(trial.anchor_version, 1)
            self.assertAlmostEqual(trial.anchor_yaw_deg, 12.5, places=5)
            yaw_after_ready = np.rad2deg(np.arctan2(clip.aligned[0, 1, 0], clip.aligned[0, 0, 0]))
            self.assertAlmostEqual(yaw_after_ready, 12.5, places=5)
            events = trial.drain_live_events()
            self.assertEqual([e[0] for e in events], ["anchored"])

            # 3) 未装填目标时按住 R1+X 超过 0.5 秒不得触发 PLAY。
            tick(6760, base=ready_base, buttons=play_btn)
            tick(7360, base=ready_base, buttons=play_btn)
            self.assertEqual(trial.phase, a483.READY)
            self.assertEqual(trial.action_number, 0)

            # 4) 首尾不连续的轨迹必须被拒绝。
            bad_joints = clip.original_joints.copy()
            bad_joints[0, 0] = 0.05
            trial.submit_live_target(1, bad_joints, {"anchor_target_m": [0.43, -0.06, 0.55]})
            tick(7380, base=ready_base, buttons=0)
            self.assertIsNone(trial.armed_aim)
            self.assertEqual(trial.drain_live_events()[0][0], "arm_rejected")

            # 5) 正常装填第 1 次目标后，需重新按住 R1+X 0.5 秒才触发 PLAY。
            j1 = clip.original_joints.copy()
            j1[1, 10] = 0.25
            aim1 = {"anchor_target_m": [0.43, -0.06, 0.55], "target_m": [0.41, -0.06, 0.53],
                    "foot_relative_target_m": [0.45, -0.07, 1.33], "maximum_press_error_m": 0.001}
            trial.submit_live_target(1, j1, aim1)
            tick(7400, base=ready_base, buttons=0)
            self.assertIsNotNone(trial.armed_aim)
            self.assertEqual(trial.drain_live_events()[0][0], "armed")

            tick(7420, base=ready_base, buttons=play_btn)
            tick(7920, base=ready_base, buttons=play_btn)
            self.assertEqual(trial.phase, a483.PLAY)
            self.assertEqual(trial.action_number, 1)
            self.assertIsNone(trial.armed_aim)
            self.assertAlmostEqual(clip.joints[1, 10], 0.25)

            # 6) PLAY 期间提交的新目标应被立刻拒绝，避免动作结束后误装填。
            trial.submit_live_target(1, j1, aim1)
            tick(7940, base=ready_base, buttons=0)
            self.assertEqual(trial.drain_live_events()[0][0], "arm_rejected")
            tick(7960, base=ready_base, buttons=0)
            tick(7980, base=ready_base, buttons=0)
            self.assertEqual(trial.phase, a483.END_HOLD)

            # 7) END_HOLD 站稳 3 秒进入 FIXED_STAND_VERIFIED，结果记录本次坐标且 R1+X 自动锁定。
            tick(11000, base=ready_base, buttons=0)
            self.assertEqual(trial.phase, a483.FIXED_STAND_VERIFIED)
            self.assertEqual(trial.result["button_target"]["anchor_target_m"], [0.43, -0.06, 0.55])
            self.assertEqual(trial.result["anchor_version"], 1)
            self.assertEqual(trial.drain_live_events()[0][0], "action_completed")

            tick(11020, base=ready_base, buttons=play_btn)
            tick(11620, base=ready_base, buttons=play_btn)
            self.assertEqual(trial.phase, a483.FIXED_STAND_VERIFIED)
            self.assertEqual(trial.action_number, 1)

            # 8) 请求 reanchor 后锚定版本升为 2，旧版本 1 的规划被拒，版本 2 规划可正常装填并执行第 2 次。
            new_base = yaw_matrix(16.0)
            trial.request_reanchor()
            tick(11640, base=new_base, buttons=0)
            self.assertEqual(trial.anchor_version, 2)
            self.assertAlmostEqual(trial.anchor_yaw_deg, 16.0, places=5)
            self.assertEqual(trial.drain_live_events()[0][0], "anchored")

            j2 = clip.original_joints.copy()
            j2[1, 10] = 0.45
            aim2 = {"anchor_target_m": [0.48, -0.06, 0.55], "target_m": [0.46, -0.06, 0.53],
                    "foot_relative_target_m": [0.50, -0.07, 1.33], "maximum_press_error_m": 0.001}
            trial.submit_live_target(1, j2, aim2)
            tick(11660, base=new_base, buttons=0)
            self.assertEqual(trial.drain_live_events()[0][0], "arm_rejected")

            trial.submit_live_target(2, j2, aim2)
            tick(11680, base=new_base, buttons=0)
            self.assertEqual(trial.drain_live_events()[0][0], "armed")
            tick(11700, base=new_base, buttons=play_btn)
            tick(12200, base=new_base, buttons=play_btn)
            self.assertEqual(trial.phase, a483.PLAY)
            self.assertEqual(trial.action_number, 2)
            self.assertAlmostEqual(clip.joints[1, 10], 0.45)


class LivePlannerSubprocessTest(unittest.TestCase):
    def test_subprocess_planner_and_coordinator_end_to_end(self):
        package = a483.A483Package(BUNDLE, LIMITS)
        available = sorted(os.sched_getaffinity(0))
        planner_cpus = frozenset(available[-2:]) if len(available) >= 2 else None

        with live_planner.LiveTargetPlanner(
            HIGH_A480.stem, LIMITS, cpu_affinity=planner_cpus
        ) as planner:
            info = planner.worker_info
            self.assertNotEqual(info["pid"], os.getpid())
            self.assertEqual(info["reference"], HIGH_A480.stem)
            self.assertEqual(info["frames"], 404)
            self.assertTrue(info["repeatable"])
            self.assertTrue(info["within_tilt_limit"])
            if planner_cpus is not None:
                self.assertEqual(set(info["cpus"]), set(planner_cpus))

            clip = planner.base_clip(package)
            anchor_q = clip.original_joints[0, :len(a483.NAMES)].copy()
            anchor_base = yaw_matrix(11.0) @ clip.orientations[0]

            desc = planner.describe_anchor(anchor_q, anchor_base)
            expected_yaw = float(np.rad2deg(np.arctan2(anchor_base[1, 0], anchor_base[0, 0])))
            self.assertAlmostEqual(desc["anchor_yaw_deg"], expected_yaw, places=5)
            self.assertGreater(desc["anchor_pelvis_height_m"], 0.70)

            p1 = (0.400, -0.070, 0.522)
            p2 = (0.450, -0.070, 0.522)
            j1, aim1 = planner.plan(anchor_q, anchor_base, p1)
            self.assertEqual(j1.shape, clip.original_joints.shape)
            self.assertLessEqual(aim1["maximum_press_error_m"], 0.01)
            np.testing.assert_allclose(j1[0, :len(a483.NAMES)], clip.original_joints[0, :len(a483.NAMES)], atol=1e-4)
            np.testing.assert_allclose(j1[-1, :len(a483.NAMES)], clip.original_joints[-1, :len(a483.NAMES)], atol=1e-4)

            j2, aim2 = planner.plan(anchor_q, anchor_base, p2, previous_target_xyz=p1)
            np.testing.assert_allclose(aim2["delta_from_previous_m"], [0.05, 0.0, 0.0], atol=1e-9)
            np.testing.assert_allclose(
                np.asarray(aim2["target_m"]) - np.asarray(aim1["target_m"]),
                [0.05, 0.0, 0.0],
                atol=1e-9,
            )

            # 不可达点应报错且不影响规划进程继续工作。
            with self.assertRaises(ValueError):
                planner.plan(anchor_q, anchor_base, (1.50, 0.0, 0.50))
            _, aim_recover = planner.plan(anchor_q, anchor_base, p1)
            self.assertLessEqual(aim_recover["maximum_press_error_m"], 0.01)

            # 验证协调器线程通过真实 pipe 接收输入、装填、支持 dx 0.05 增量和快速干净退出。
            n = len(a483.NAMES)
            state = np.zeros((n, 4))
            state[:, 0] = anchor_q
            feet = np.zeros(3)
            plan = SimpleNamespace(
                reference=a483.StandingReference(anchor_q, anchor_base),
                original=np.zeros((n, 6)),
                control=SimpleNamespace(record_position_target=lambda _p: None),
                anchor=feet.copy(),
            )
            clock = SimpleNamespace(now=0, buttons=0)
            observer = SimpleNamespace(remote=lambda: (clock.now, clock.buttons, False))
            trial = a483.A483Trial(package, clip, repeat=True, live_target=True)
            trial.begin(plan, observer, 0)
            trial.phase = a483.STAND

            read_fd, write_fd = os.pipe()
            output = io.StringIO()
            with TemporaryDirectory() as tmpdir:
                log_path = Path(tmpdir) / "live_targets.jsonl"
                with (
                    os.fdopen(read_fd, "r", encoding="utf-8", closefd=True) as reader,
                    os.fdopen(write_fd, "w", encoding="utf-8", closefd=True) as writer,
                    patch.object(runtime, "monotonic_ns", lambda: clock.now),
                    live_planner.LiveTargetCoordinator(
                        trial, planner, reference_name=HIGH_A480.stem,
                        stream=reader, out=output, log_path=log_path,
                    ),
                ):
                    # 推进 3 秒站稳触发锚定。
                    for ms in (0, 3100):
                        clock.now = ms * 1_000_000
                        trial.update(state, anchor_base, np.zeros(3), clock.now, foot_separation=feet)
                    self.assertEqual(trial.phase, a483.READY)

                    def wait_until_armed(expected_x, timeout=8.0):
                        deadline = monotonic() + timeout
                        while monotonic() < deadline:
                            clock.now += 20_000_000
                            trial.update(state, anchor_base, np.zeros(3), clock.now, foot_separation=feet)
                            if (trial.armed_aim is not None
                                    and abs(trial.armed_aim["anchor_target_m"][0] - expected_x) < 1e-6):
                                return
                            sleep(0.02)
                        self.fail(f"等待装填 X={expected_x} 超时，输出：\n{output.getvalue()}")

                    writer.write("0.400 -0.070 0.522\n")
                    writer.flush()
                    wait_until_armed(0.400)

                    # 输入不可达点后原装填保持有效，再输入 dx 0.05 成功偏移 +5 cm。
                    writer.write("1.800 0.0 0.500\n")
                    writer.write("dx 0.05\n")
                    writer.flush()
                    wait_until_armed(0.450)
                    np.testing.assert_allclose(
                        trial.armed_aim["delta_from_previous_m"], [0.05, 0.0, 0.0], atol=1e-9
                    )

                    # 退出上下文时即便写端未关也应在 1 秒内迅速结束，不卡死。
                    t0 = monotonic()
                elapsed = monotonic() - t0
                self.assertLess(elapsed, 0.9)
                rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
                event_names = [row["event"] for row in rows]
                self.assertIn("anchored", event_names)
                self.assertIn("plan_rejected", event_names)
                self.assertEqual(event_names.count("armed"), 2)

    def test_control_affinity_guard_restores_original_affinity(self):
        original = os.sched_getaffinity(0)
        subset = frozenset(sorted(original)[:1])
        with live_planner.control_affinity_guard(subset):
            self.assertEqual(os.sched_getaffinity(0), set(subset))
        self.assertEqual(os.sched_getaffinity(0), original)

    def test_all_five_executable_button_motions_are_full_spec_and_repeatable(self):
        from button_deployment.__main__ import CALIBRATIONS, load_calibrated_clip, maximum_tilt

        package = a483.A483Package(BUNDLE, LIMITS)
        n = len(a483.NAMES)
        full_spec = {
            "high_button_push_001__A480",
            "high_button_push_001__A482",
            "high_button_push_001__A483",
            "mid_button_push_002__A484",
            "mid_button_under_push_001__A480",
        }
        seen = set()
        for entry in CALIBRATIONS:
            stem = entry.path.stem
            if stem not in full_spec:
                continue
            seen.add(stem)
            self.assertIsNotNone(entry.press_offset, stem)
            self.assertTrue(entry.limit_approach, stem)
            self.assertIsNotNone(entry.play_arm_damping, stem)
            self.assertGreaterEqual(entry.hold_frames, 14, stem)
            _, clip, ref_pelvis = load_calibrated_clip(package, stem)
            self.assertLessEqual(maximum_tilt(clip), package.motor.max_tilt, stem)
            np.testing.assert_allclose(clip.original_joints[0, :n], clip.original_joints[-1, :n], atol=1e-6)
            np.testing.assert_allclose(clip.orientations[0], clip.orientations[-1], atol=1e-6)
            anchor = (clip.original_joints[0, :n].copy(), yaw_matrix(10.0) @ clip.orientations[0])
            joints, aim = live_planner.plan_from_anchor(
                entry, clip, ref_pelvis, package, anchor, entry.target
            )
            self.assertLessEqual(aim["maximum_press_error_m"], 0.01, stem)
            self.assertTrue(aim["within_tilt_limit"], stem)
            np.testing.assert_allclose(joints[0, :n], clip.original_joints[0, :n], atol=1e-4)
            np.testing.assert_allclose(joints[-1, :n], clip.original_joints[-1, :n], atol=1e-4)
        self.assertEqual(seen, full_spec)


if __name__ == "__main__":
    unittest.main()
