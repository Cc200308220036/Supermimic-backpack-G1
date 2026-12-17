"""验证零 PyTorch 依赖的真机部署运行时与 A483 离线预检闭环。"""

from pathlib import Path
import sys
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
REAL_DIR = ROOT / "deploy/real_robot"
if str(REAL_DIR) not in sys.path:
    sys.path.insert(0, str(REAL_DIR))

from deploy.real_robot.latent_runtime import (  # noqa: E402
    LatentButtonController,
    Stage,
    TaskStateNP,
    load_joint_rows,
    retract_reason_np,
    validate_workspace_target,
)
from scripts.eval_sim2sim_grid import NativeTrial  # noqa: E402

ONNX_PATH = ROOT / "runs/ref-anchor/policy_ref_2450.onnx"
CKPT_PATH = ROOT / "runs/ref-anchor/ref-2450.pt"
ANCHOR_PATH = ROOT / "configs/mid_high_anchor.npz"
ARMS_PATH = ROOT / "configs/mid_high_arms.npz"
FORCE_PATH = ROOT / "configs/force_trigger.yaml"
ROWS_PATH = REAL_DIR / "joint_rows.json"
REPLAY_PATH = REAL_DIR / "replay_traces.npz"


class RealRobotRuntimeTests(unittest.TestCase):
    def test_workspace_bounds_and_task_state_transitions(self):
        validate_workspace_target(np.array([0.486, -0.035, 0.005]))
        validate_workspace_target(np.array([0.400, -0.070, 0.522]))
        with self.assertRaises(ValueError):
            validate_workspace_target(np.array([0.70, 0.0, 0.2]))
        with self.assertRaises(ValueError):
            validate_workspace_target(np.array([0.45, 0.0, -0.25]))

        ts = TaskStateNP()
        for _ in range(5):
            trig, done = ts.advance(0.02, 0.08, 0.3, True, force_return=False, trajectory_ready=True)
            self.assertFalse(trig or done)
        self.assertEqual(ts.stage, Stage.PUSH)
        cfg = yaml.safe_load(FORCE_PATH.read_text())
        self.assertEqual(retract_reason_np(Stage.PUSH, 0.2, 16.0, 0.01, cfg), "force")
        self.assertIsNone(retract_reason_np(Stage.PUSH, 0.2, 16.0, 0.03, cfg))
        trig, done = ts.advance(0.08, 0.0, 0.3, True, force_return=True, trajectory_ready=True)
        self.assertTrue(trig)
        self.assertFalse(done)
        self.assertEqual(ts.stage, Stage.RETRACT)
        trig, done = ts.advance(0.3, 0.2, 0.03, True, force_return=False, trajectory_ready=True)
        self.assertEqual(ts.stage, Stage.SETTLE)
        for i in range(30):
            _, done = ts.advance(0.3, 0.2, 0.03, True, force_return=False, trajectory_ready=True)
            self.assertEqual(done, i == 29)

    @unittest.skipUnless(ONNX_PATH.is_file() and CKPT_PATH.is_file(), "缺少 ref-2450 权重或 ONNX")
    def test_numpy_onnx_controller_matches_pytorch_step_by_step(self):
        rows = load_joint_rows(ROWS_PATH)
        force_cfg = yaml.safe_load(FORCE_PATH.read_text())
        ctrl = LatentButtonController(
            ONNX_PATH,
            ANCHOR_PATH,
            ARMS_PATH,
            rows,
            force_cfg,
            intra_op_threads=1,
            allow_reference_fallback=True,
        )
        tr = NativeTrial(CKPT_PATH, firm_stop=True)
        orig_reset = tr.policy.reset
        orig_jt = tr.policy.joint_targets
        max_err = [0.0]

        def wrap_reset(sensor, rotation, idle_local=None, normal_local=None):
            orig_reset(sensor, rotation, idle_local, normal_local)
            ctrl.reset(sensor, rotation, idle_local, normal_local)

        def wrap_jt(sensor, goal, rotation, stage, age, geometry=None):
            c_pt, r_pt = orig_jt(sensor, goal, rotation, stage, age, geometry)
            geom = tuple(g.numpy()[0] for g in geometry)
            c_ox, r_ox = ctrl.joint_targets(
                sensor, goal, rotation, int(stage.item()), int(age.item()), geom
            )
            max_err[0] = max(max_err[0], float(np.abs(c_pt - c_ox).max()))
            self.assertEqual(bool(r_pt.item()), bool(r_ox))
            return c_pt, r_pt

        tr.policy.reset = wrap_reset
        tr.policy.joint_targets = wrap_jt
        res = tr.run((0.486, -0.035, 0.005), mode="force")
        self.assertTrue(res["success"])
        self.assertLess(max_err[0], 5e-5)

    @unittest.skipUnless(ONNX_PATH.is_file() and REPLAY_PATH.is_file(), "缺少真机离线回放资产")
    def test_offline_a483_replay_preflight(self):
        g1_work = ROOT.parent / "G1_work"
        if str(g1_work) not in sys.path:
            sys.path.insert(0, str(g1_work))
        from standing_handover_fixed import a483
        from standing_handover_fixed.observe_robot import HERE as SH_HERE
        from deploy.real_robot import latent_button_live as live
        from deploy.real_robot.latent_runtime import ArmKinematicsNP

        rows = load_joint_rows(ROWS_PATH)
        force_cfg = yaml.safe_load(FORCE_PATH.read_text())
        LatentButtonPackage, LatentButtonPlanner, LatentButtonTrial = live.create_latent_classes()
        bundle = SH_HERE / "assets/standing.npz"
        limits = ROOT.parent / "checkpoint_test/configs/live_limits.a483.json"
        neutral = ROOT.parent / "checkpoint_test/configs/standing_neutral.npz"
        pkg = LatentButtonPackage(bundle, limits)
        pkg.infer = lambda h, g: np.zeros(len(a483.NAMES), dtype=np.float32)
        clip = live._build_neutral_clip(pkg, neutral)
        planner = LatentButtonPlanner(clip, pkg)
        q0 = clip.original_joints[0, : len(a483.NAMES)]
        joints, aim = planner.plan(
            q0, clip.orientations[0], [0.435, -0.085, 0.18], previous_target_xyz=[0.40, -0.05, 0.15]
        )
        self.assertEqual(joints.shape, clip.original_joints.shape)
        self.assertEqual(aim["anchor_target_m"], [0.435, -0.085, 0.18])
        # 校验 LiveTargetCoordinator 手输与视觉路径必需的全部键。
        for key in (
            "anchor_target_m",
            "foot_relative_target_m",
            "target_m",
            "height_above_ground_m",
            "anchor_pelvis_position_m",
            "anchor_pelvis_height_m",
            "anchor_yaw_deg",
            "maximum_press_error_m",
            "maximum_reference_tilt_deg",
            "within_tilt_limit",
            "plan_duration_ms",
            "delta_from_previous_m",
        ):
            self.assertIn(key, aim)
        self.assertTrue(aim["within_tilt_limit"])
        # 校验偏航 45° 后水平骨盆系锚点坐标不变、偏航角按预期偏移。
        th = np.deg2rad(45.0)
        rz = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
        anc0 = planner.describe_anchor(q0, clip.orientations[0])
        anc45 = planner.describe_anchor(q0, rz @ clip.orientations[0])
        np.testing.assert_allclose(
            anc0["anchor_pelvis_position_m"], anc45["anchor_pelvis_position_m"], atol=1e-6
        )
        self.assertAlmostEqual(anc45["anchor_yaw_deg"] - anc0["anchor_yaw_deg"], 45.0, places=5)
        kin = ArmKinematicsNP(live._load_kinematics_model(), rows)
        ctrl = LatentButtonController(
            ONNX_PATH, ANCHOR_PATH, ARMS_PATH, rows, force_cfg, allow_reference_fallback=True
        )
        rep = live.replay_preflight(pkg, clip, ctrl, kin, LatentButtonTrial, REPLAY_PATH)
        self.assertTrue(rep["cases"]["mid_cal"]["ended_in_end_hold"])
        self.assertTrue(rep["cases"]["high_cal"]["ended_in_end_hold"])
        self.assertTrue(rep["cases"]["mid_cal"]["left_right_pd_strict_match"])
        self.assertTrue(rep["cases"]["high_cal"]["left_right_pd_strict_match"])

        # 验证 live_target + record_arm_torque 开启时 submit_live_target 能正常装填且不被拒绝。
        from types import SimpleNamespace
        from standing_handover_fixed.control import StandingModel, StandingReference

        live_trial = LatentButtonTrial(
            pkg, clip, ctrl, kin, repeat=True, live_target=True, stop_force_n=15.0
        )
        rot0 = clip.orientations[0].copy()
        plan = SimpleNamespace(
            control=StandingModel(pkg.layout),
            reference=StandingReference(q0, rot0),
            anchor=pkg.geometry.separation(q0, rot0),
            original=np.column_stack((np.zeros((len(a483.NAMES), 5)), np.ones(len(a483.NAMES)))),
        )
        live_trial.begin(plan, None, 0)
        live_trial.phase = a483.READY
        live_trial._capture_anchor(q0, rot0)
        live_trial.submit_live_target(live_trial.anchor_version, joints, aim)
        state = np.c_[q0, np.zeros_like(q0), np.zeros_like(q0), np.ones(len(a483.NAMES))]
        live_trial._process_live_commands(state, rot0, can_arm=True, stable_duration=4.0)
        events = live_trial.drain_live_events()
        self.assertTrue(any(ev[0] == "armed" for ev in events), f"未产生 armed 事件: {events}")
        self.assertIsNotNone(live_trial.armed_aim)
        self.assertEqual(live_trial.armed_aim["anchor_target_m"], [0.435, -0.085, 0.18])
