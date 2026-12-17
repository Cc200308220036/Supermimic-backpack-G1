import io
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from button_deployment import live_planner
from button_deployment.__main__ import BUNDLE, LIMITS, MID_A484, load_calibrated_clip
from button_deployment.vision_bridge import VisionConfig, detect_in_anchor_frame
from standing_handover_fixed import a483, robot_runtime as runtime

import sys

_WS_ROOT = Path(__file__).resolve().parents[2]
if str(_WS_ROOT) not in sys.path:
    sys.path.insert(0, str(_WS_ROOT))

from g1_vision.kinematics import (
    D435_PITCH_RAD,
    R_D435_TO_OPTICAL,
    TORSO_D435_XYZ,
    WAIST_ROLL_ORIGIN,
    pelvis_body_to_anchor_horiz_rotation,
    rotate_normal_to_anchor_horiz,
    transform_camera_point_to_anchor_horiz,
)


def _rot_x(deg):
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_y(deg):
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot_z(deg):
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _anchor_horiz_point_to_optical(point_anchor_horiz, anchor_q, anchor_base, optical_offset=(0.0, 0.0, 0.0)):
    """Exact inverse helper: project a known horizontal-anchor 3D point back into camera optical frame."""
    res = transform_camera_point_to_anchor_horiz(
        (0.0, 0.0, 0.0), anchor_q, anchor_base, optical_offset_in_d435=optical_offset
    )
    t_inv = np.linalg.inv(res.T_anchor_horiz_to_optical)
    p_opt = (t_inv @ np.array([*point_anchor_horiz, 1.0], dtype=float))[:3]
    return tuple(float(v) for v in p_opt)


class VisionKinematicsAndCommandTest(unittest.TestCase):
    def test_anchor_horiz_roundtrip_with_yaw_pitch_roll_and_waist(self):
        anchor_q = np.zeros(29, dtype=float)
        anchor_q[12] = math.radians(-4.7)
        anchor_q[13] = math.radians(1.2)
        anchor_q[14] = math.radians(9.5)
        anchor_base = _rot_z(37.0) @ _rot_y(-6.0) @ _rot_x(2.1)

        true_target_horiz = (0.486, -0.035, 0.005)
        p_opt = _anchor_horiz_point_to_optical(true_target_horiz, anchor_q, anchor_base)
        res = transform_camera_point_to_anchor_horiz(p_opt, anchor_q, anchor_base)

        np.testing.assert_allclose(res.anchor_horiz_xyz, true_target_horiz, atol=1e-7)
        # Pelvis pitch=-6 deg must produce a significant Z difference vs tilted pelvis body frame
        self.assertGreater(abs(res.anchor_horiz_xyz[2] - res.pelvis_body_xyz[2]), 0.03)
        self.assertAlmostEqual(res.anchor_yaw_deg, 37.0, places=1)

        # Vertical wall normal in horizontal anchor frame is (-1, 0, 0) -> tilt_from_vertical = 0 deg
        n_opt = res.T_anchor_horiz_to_optical[:3, :3].T @ np.array([-1.0, 0.0, 0.0])
        n_h, tilt = rotate_normal_to_anchor_horiz(n_opt, anchor_q, anchor_base)
        np.testing.assert_allclose(n_h, [-1.0, 0.0, 0.0], atol=1e-7)
        self.assertAlmostEqual(tilt, 0.0, places=5)

    def test_optical_offset_applies_in_d435_frame(self):
        anchor_q = np.zeros(29, dtype=float)
        anchor_base = np.eye(3)
        offset = (0.01, 0.015, -0.005)
        true_pt = (0.45, -0.04, 0.05)
        p_opt = _anchor_horiz_point_to_optical(true_pt, anchor_q, anchor_base, optical_offset=offset)
        res = transform_camera_point_to_anchor_horiz(
            p_opt, anchor_q, anchor_base, optical_offset_in_d435=offset
        )
        np.testing.assert_allclose(res.anchor_horiz_xyz, true_pt, atol=1e-7)

    def test_parse_vision_commands(self):
        for cmd in ("v", "vision", "detect", "V"):
            self.assertEqual(live_planner.parse_live_command(cmd), ("vision", None, "vision"))
        for cmd in ("vp", "vcheck", "preview"):
            self.assertEqual(
                live_planner.parse_live_command(cmd), ("vision_preview", None, "vision_preview")
            )
        with self.assertRaises(ValueError):
            live_planner.parse_live_command("v extra")
        with self.assertRaises(ValueError):
            live_planner.parse_live_command("vp extra")

    def test_detect_in_anchor_frame_with_mock_capture(self):
        anchor_q = np.zeros(29)
        anchor_q[14] = math.radians(6.57)
        anchor_base = _rot_z(-15.0) @ _rot_y(-4.4)
        expected = (0.486, -0.035, 0.005)
        p_opt = _anchor_horiz_point_to_optical(expected, anchor_q, anchor_base)

        def fake_capture(_cfg, _save_dir, _tag):
            return {
                "ok": True,
                "timestamp": 1234.5,
                "elapsed_ms": 42.0,
                "camera": {"host": "192.168.123.164", "serial_number": "346522073840"},
                "camera_optical_xyz": list(p_opt),
                "board_normal_opt": [0.0, 0.7071, -0.7071],
                "pixel": {"u": 372.8, "v": 220.5, "radius_px": 22.0, "bbox": [350, 200, 44, 42]},
                "shape": {"est_diameter_mm": 30.0},
                "depth": {"z_median_m": p_opt[2]},
                "multiframe": {"valid_frames": 5, "total_frames": 5, "spread_mm": 1.2},
                "saved": {},
            }

        with TemporaryDirectory() as tmp:
            info = detect_in_anchor_frame(
                anchor_q, anchor_base, VisionConfig(),
                save_dir=Path(tmp), tag="unit_test",
                optical_capture_fn=fake_capture,
            )
            np.testing.assert_allclose(info["anchor_horiz_xyz"], expected, atol=1e-4)
            self.assertTrue(Path(info["saved"]["vision_json_path"]).is_file())


class MidA484VisionClosedLoopTest(unittest.TestCase):
    def test_mid_a484_auto_vision_arm_play_and_redetect(self):
        package = a483.A483Package(BUNDLE, LIMITS)
        entry, clip_ref, _ = load_calibrated_clip(package, MID_A484.stem)
        q0 = clip_ref.original_joints[0, : len(a483.NAMES)].copy()
        anchor_base = _rot_z(12.0) @ clip_ref.orientations[0]

        # Prepare a small helper python script that simulates g1_vision.capture_optical
        # returning target1 on 1st call (auto on anchor), target2 on 2nd (vp preview),
        # unreachable on 3rd (v rejected), and target2 on 4th (v re-arm for 2nd press).
        t1 = (0.486, -0.035, 0.005)
        t2 = (0.440, -0.090, 0.120)
        t_bad = (1.500, 0.000, 0.050)
        seq_pts = [
            _anchor_horiz_point_to_optical(t1, q0, anchor_base),
            _anchor_horiz_point_to_optical(t2, q0, anchor_base),
            _anchor_horiz_point_to_optical(t_bad, q0, anchor_base),
            _anchor_horiz_point_to_optical(t2, q0, anchor_base),
        ]

        with TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            seq_file = tmp / "seq.json"
            seq_file.write_text(json.dumps({"idx": 0, "pts": [list(p) for p in seq_pts]}))

            # Build a fake g1_vision package overlay that keeps real kinematics.py
            # and mocks capture_optical.py for deterministic offline CI verification.
            fake_pkg = tmp / "g1_vision"
            fake_pkg.mkdir()
            (fake_pkg / "__init__.py").write_text("")
            (fake_pkg / "kinematics.py").symlink_to(_WS_ROOT / "g1_vision" / "kinematics.py")
            (fake_pkg / "capture_optical.py").write_text(
                "import json, sys\n"
                "from pathlib import Path\n"
                f"SEQ = Path({str(seq_file)!r})\n"
                "if '--probe-only' in sys.argv:\n"
                "    print(json.dumps({'ok': True, 'host': 'mock', 'serial_number': 'MOCK', 'status': 'ready'}))\n"
                "    raise SystemExit(0)\n"
                "data = json.loads(SEQ.read_text())\n"
                "idx = data['idx']\n"
                "pt = data['pts'][min(idx, len(data['pts']) - 1)]\n"
                "data['idx'] = idx + 1\n"
                "SEQ.write_text(json.dumps(data))\n"
                "print(json.dumps({\n"
                "    'ok': True, 'timestamp': 1000.0 + idx, 'elapsed_ms': 25.0,\n"
                "    'camera': {'host': 'mock', 'serial_number': 'MOCK', 'status': 'ready'},\n"
                "    'camera_optical_xyz': pt, 'board_normal_opt': None,\n"
                "    'pixel': {'u': 360.0, 'v': 220.0, 'radius_px': 22.0, 'bbox': [338, 198, 44, 44]},\n"
                "    'shape': {'est_diameter_mm': 30.0}, 'depth': {'z_median_m': pt[2]},\n"
                "    'multiframe': {'valid_frames': 5, 'total_frames': 5, 'spread_mm': 0.8},\n"
                "    'saved': {},\n"
                "}))\n"
            )

            wrapper = tmp / "fake_vision_py.sh"
            wrapper.write_text(
                f"#!/usr/bin/env bash\n"
                f"exec {sys.executable!r} \"$@\"\n"
            )
            wrapper.chmod(0o755)

            vision_cfg = VisionConfig(
                auto_on_anchor=True,
                vision_python=str(wrapper),
                vision_pythonpath=str(tmp),
            )

            available = sorted(os.sched_getaffinity(0))
            planner_cpus = frozenset(available[-2:]) if len(available) >= 2 else None
            with live_planner.LiveTargetPlanner(
                MID_A484.stem, LIMITS, cpu_affinity=planner_cpus
            ) as planner:
                info = planner.worker_info
                self.assertEqual(info["reference"], MID_A484.stem)
                self.assertEqual(info["frames"], 229)
                self.assertTrue(info["repeatable"])
                self.assertTrue(info["within_tilt_limit"])

                probe = planner.probe_vision(vision_cfg)
                self.assertTrue(probe["ok"])

                clip = planner.base_clip(package)
                n = len(a483.NAMES)
                state = np.zeros((n, 4))
                state[:, 0] = q0
                feet = np.zeros(3)
                plan = SimpleNamespace(
                    reference=a483.StandingReference(q0, anchor_base),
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
                log_path = tmp / "live_targets.jsonl"
                vision_dir = tmp / "vision"

                with (
                    os.fdopen(read_fd, "r", encoding="utf-8", closefd=True) as reader,
                    os.fdopen(write_fd, "w", encoding="utf-8", closefd=True) as writer,
                    patch.object(runtime, "monotonic_ns", lambda: clock.now),
                    live_planner.LiveTargetCoordinator(
                        trial, planner, reference_name=MID_A484.stem,
                        stream=reader, out=output, log_path=log_path,
                        vision_config=vision_cfg, vision_dir=vision_dir,
                    ),
                ):
                    # 1) R1+Y stand settles 3s -> READY -> anchored -> auto-vision detects t1 & arms!
                    for ms in (0, 3100):
                        clock.now = ms * 1_000_000
                        trial.update(state, anchor_base, np.zeros(3), clock.now, foot_separation=feet)
                    self.assertEqual(trial.phase, a483.READY)

                    def wait_armed(expected_x, timeout=10.0):
                        deadline = monotonic() + timeout
                        while monotonic() < deadline:
                            clock.now += 20_000_000
                            trial.update(state, anchor_base, np.zeros(3), clock.now, foot_separation=feet)
                            if (
                                trial.armed_aim is not None
                                and abs(trial.armed_aim["anchor_target_m"][0] - expected_x) < 1e-3
                            ):
                                return
                            sleep(0.02)
                        self.fail(f"Timed out waiting for armed X={expected_x}\n{output.getvalue()}")

                    wait_armed(t1[0])
                    np.testing.assert_allclose(trial.armed_aim["anchor_target_m"], t1, atol=1e-3)
                    self.assertIn("vision", trial.armed_aim)

                    # 2) Press R1+X for 0.5s -> triggers PLAY of 229-frame mid_button_push_002__A484!
                    play_btn = a483.remote_pair("X").buttons
                    for _ in range(28):
                        clock.now += 20_000_000
                        clock.buttons = play_btn
                        trial.update(state, anchor_base, np.zeros(3), clock.now, foot_separation=feet)
                        if trial.phase == a483.PLAY:
                            trial.target_written(trial.phase, trial.step, clock.now)
                            break
                    self.assertEqual(trial.phase, a483.PLAY)
                    self.assertEqual(trial.action_number, 1)

                    # Step through all 229 frames -> END_HOLD -> 3s settle -> FIXED_STAND_VERIFIED
                    clock.buttons = 0
                    for _ in range(229):
                        clock.now += 20_000_000
                        trial.update(state, anchor_base, np.zeros(3), clock.now, foot_separation=feet)
                        if trial.phase == a483.PLAY:
                            trial.target_written(trial.phase, trial.step, clock.now)
                    self.assertEqual(trial.phase, a483.END_HOLD)
                    for _ in range(160):
                        clock.now += 20_000_000
                        trial.update(state, anchor_base, np.zeros(3), clock.now, foot_separation=feet)
                        if trial.phase == a483.FIXED_STAND_VERIFIED:
                            break
                    self.assertEqual(trial.phase, a483.FIXED_STAND_VERIFIED)
                    self.assertIsNone(trial.armed_aim)

                    # 3) Preview (`vp`) detects t2 WITHOUT arming R1+X
                    writer.write("vp\n")
                    writer.flush()
                    deadline = monotonic() + 8.0
                    while monotonic() < deadline and "0.4400" not in output.getvalue():
                        clock.now += 20_000_000
                        trial.update(state, anchor_base, np.zeros(3), clock.now, foot_separation=feet)
                        sleep(0.02)
                    self.assertIn("0.4400", output.getvalue())
                    self.assertIsNone(trial.armed_aim)

                    # 4) `v` hits unreachable t_bad -> rejected safely, then `v` detects t2 & re-arms!
                    writer.write("v\n")
                    writer.flush()
                    deadline = monotonic() + 8.0
                    while monotonic() < deadline and "视觉规划拒绝" not in output.getvalue():
                        clock.now += 20_000_000
                        trial.update(state, anchor_base, np.zeros(3), clock.now, foot_separation=feet)
                        sleep(0.02)
                    self.assertIn("视觉规划拒绝", output.getvalue())
                    self.assertIsNone(trial.armed_aim)

                    writer.write("v\n")
                    writer.flush()
                    wait_armed(t2[0])
                    np.testing.assert_allclose(trial.armed_aim["anchor_target_m"], t2, atol=1e-3)

                rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
                events = [r["event"] for r in rows]
                self.assertIn("anchored", events)
                self.assertEqual(events.count("vision_detected"), 4)
                self.assertEqual(events.count("armed"), 2)
                self.assertIn("plan_rejected", events)
                self.assertIn("action_completed", events)


if __name__ == "__main__":
    unittest.main()
