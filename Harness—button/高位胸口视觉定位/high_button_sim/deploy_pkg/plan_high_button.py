"""用胸口相机（chest_camera）SAM 3 骨盆定位预览与转换高位按键（A480）坐标。"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from time import monotonic

import numpy as np

PACKAGE = Path(__file__).resolve().parent
MOTION = PACKAGE / "motion"
REFERENCES = {
    "high": "high_button_push_001__A480",
}
MAX_RECEIPT_GAP_S = 0.15


def save_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def world_from_level(base: np.ndarray) -> np.ndarray:
    forward = np.asarray(base[:2, 0], dtype=float).copy()
    length = float(np.linalg.norm(forward))
    if length < 1e-6:
        raise ValueError("骨盆前向的水平投影过小")
    x, y = forward / length
    return np.array([[x, -y, 0.0], [y, x, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def capture(run: Path, *, stop=None, query: str = "blue button", offset_mm=(0.0, 0.0, 0.0)):
    stdout = run / "camera.stdout.log"
    cmd = [
        sys.executable, "-B", str(PACKAGE / "detect_high_button.py"),
        "--once", "--query", query,
        "--offset-mm", *(str(v) for v in offset_mm),
        "--save",
    ]
    with (run / "camera.log").open("w", encoding="utf-8") as log, stdout.open("w", encoding="utf-8") as output:
        with subprocess.Popen(cmd, cwd=PACKAGE, stdout=output, stderr=log, text=True) as process:
            try:
                if stop is None:
                    process.wait(timeout=90)
                else:
                    deadline = monotonic() + 90
                    while process.poll() is None:
                        if stop.wait(0.1):
                            raise RuntimeError("胸口视觉采集随本次遥控会话结束")
                        if monotonic() >= deadline:
                            raise RuntimeError("等待胸口视觉采集超过 90 秒")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
    if process.returncode:
        raise RuntimeError(f"胸口视觉进程退出，返回值 {process.returncode}。查看 {run / 'camera.log'}")
    raw_text = stdout.read_text(encoding="utf-8").strip()
    start = raw_text.find("{")
    if start < 0:
        raise RuntimeError(f"胸口视觉进程未输出有效 JSON。查看 {stdout}")
    return json.loads(raw_text[start:])


def observation_target(observation: dict):
    from standing_handover_fixed.geometry import rotation
    from standing_handover_fixed.observe_robot import NAMES

    if not isinstance(observation, dict) or not isinstance(observation.get("detections"), list):
        raise ValueError("单帧胸口观测需包含候选列表")
    detections = [
        candidate for candidate in observation["detections"]
        if isinstance(candidate, dict) and candidate.get("pelvis_localization") is not None
    ]
    if not detections:
        raise ValueError("当前胸口画面没有有效的骨盆键帽定位，请检查提示词或按键是否在胸口视野内")
    if len(detections) != 1:
        raise ValueError(f"当前胸口画面有 {len(detections)} 个有效骨盆定位，请让待按高位键帽单独入镜")
    detection = detections[0]
    localization = detection["pelvis_localization"]
    body = np.asarray(localization["position_m"], dtype=float)
    if localization.get("coordinate_frame") != "pelvis" or body.shape != (3,) or not np.isfinite(body).all():
        raise ValueError("胸口骨盆坐标需要三个有限的米制数值")

    state = observation.get("robot_state")
    if not isinstance(state, dict) or state.get("state_tick") != localization.get("state_tick"):
        raise ValueError("胸口骨盆定位缺少与之配对的关节与姿态读数")
    image_time = datetime.fromisoformat(observation["rgb_received_at"])
    state_time = datetime.fromisoformat(state["received_at"])
    depth_time = datetime.fromisoformat(observation["depth_received_at"])
    if any(t.utcoffset() is None for t in (image_time, state_time, depth_time)):
        raise ValueError("彩色图、深度和状态接收时间需包含时区")
    gaps = (
        abs((image_time - state_time).total_seconds()),
        abs((image_time - depth_time).total_seconds()),
    )
    if max(gaps) > MAX_RECEIPT_GAP_S:
        raise ValueError(f"彩色图与深度或状态的接收时间相差 {max(gaps) * 1000:.1f} ms，超过 {MAX_RECEIPT_GAP_S * 1000:.0f} ms")

    joint_map = state.get("joint_position_rad")
    if not isinstance(joint_map, dict):
        raise ValueError("胸口观测缺少 29 轴关节位置 joint_position_rad")
    joint_angles = np.array([joint_map[name] for name in NAMES], dtype=float)
    quaternion = np.asarray(state.get("quaternion_wxyz"), dtype=float)
    if joint_angles.shape != (len(NAMES),) or not np.isfinite(joint_angles).all():
        raise ValueError("关节位置记录无效")
    if quaternion.shape != (4,) or not 0.95 < np.linalg.norm(quaternion) < 1.05:
        raise ValueError("骨盆姿态四元数无效")
    pelvis_to_world = rotation(quaternion)

    # 优先采用 chest_pelvis.py 已含 horiz_offset_m 补偿的 pelvis_horiz_m；若缺失则按骨盆姿态重算
    if "pelvis_horiz_m" in localization:
        horizontal = np.asarray(localization["pelvis_horiz_m"], dtype=float)
        if horizontal.shape != (3,) or not np.isfinite(horizontal).all():
            raise ValueError("水平骨盆坐标 pelvis_horiz_m 无效")
    else:
        horizontal = world_from_level(pelvis_to_world).T @ pelvis_to_world @ body
    return detection, (joint_angles, pelvis_to_world), horizontal


def vision_in_anchor(observation: dict, anchor_pose):
    from button_deployment.__main__ import pelvis_positions

    detection, capture_pose, capture_target = observation_target(observation)
    anchor_pelvis, capture_pelvis = pelvis_positions([anchor_pose, capture_pose])
    anchor_from_capture = world_from_level(anchor_pose[1]).T @ world_from_level(capture_pose[1])
    # 双足位置固定，以共享双足中点为原点，把胸口采图时的键帽点换算到 R1+Y 站稳锚点水平骨盆系
    target = anchor_from_capture @ (capture_target + capture_pelvis) - anchor_pelvis
    camera = detection["localization"]
    return {
        "camera": observation.get("camera", "chest_camera"),
        "frame_id": observation["frame_id"],
        "rgb_received_at": observation["rgb_received_at"],
        "state_tick": observation["robot_state"]["state_tick"],
        "pixel": camera.get("selected_pixel"),
        "score": detection["score"],
        "camera_optical_xyz": camera["position_m"],
        "pelvis_body_xyz": detection["pelvis_localization"]["position_m"],
        "capture_horiz_xyz": capture_target.tolist(),
        "anchor_horiz_xyz": target.tolist(),
        "capture_pelvis_position_m": capture_pelvis.tolist(),
        "anchor_pelvis_position_m": anchor_pelvis.tolist(),
        "horiz_offset_m": detection["pelvis_localization"].get("horiz_offset_m", [0.0, 0.0, 0.0]),
        "elapsed_ms": observation.get("inference_ms", 0),
    }


def plan(pose, target, run: Path):
    from button_deployment.__main__ import BUNDLE, LIMITS, export_reference, load_calibrated_clip
    from button_deployment.high_control import HighPressPlanner
    from button_deployment.live_planner import plan_from_anchor
    from standing_handover_fixed.a483 import A483Package
    from standing_handover_fixed.a483_reach import MIDDLE_TCP_SITE

    package = A483Package(BUNDLE, LIMITS, match_right_arm_gains=True)
    entry, clip, reference_pelvis = load_calibrated_clip(package, REFERENCES["high"])
    arm_press = HighPressPlanner(clip)
    joints, aim = plan_from_anchor(
        entry, clip, reference_pelvis, package, pose, target,
        arm_press=arm_press, tcp_site=MIDDLE_TCP_SITE, reference_push=True,
    )
    if not aim["within_tilt_limit"]:
        raise ValueError("参考动作的骨盆倾角超过当前现场限值")
    aim.pop("_press_profile", None)
    clip.joints = joints
    with (run / "preview_reference.npz").open("xb") as output:
        export_reference(output, package, clip, aim)
    return aim


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observation", type=Path, help="读取已保存的胸口单帧观测 JSON，省略时实时取帧")
    parser.add_argument("--query", default="blue button", help="SAM 3 提示词（默认 blue button）")
    parser.add_argument("--offset-mm", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("DX", "DY", "DZ"))
    parser.add_argument("--plan", action="store_true", help="完成胸口定位后同步规划高位 A480 轨迹")
    args = parser.parse_args()

    sys.path.insert(0, str(MOTION / "G1_work"))
    runs = PACKAGE / "runs"
    runs.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    run = Path(mkdtemp(prefix=f"{stamp}-high-plan-", dir=runs))
    report = {
        "run_dir": str(run),
        "source": "saved_observation" if args.observation else "chest_camera",
        "reference": REFERENCES["high"],
        "planned": False,
    }
    try:
        observation = (
            json.loads(args.observation.read_text(encoding="utf-8"))
            if args.observation else capture(run, query=args.query, offset_mm=tuple(args.offset_mm))
        )
        save_json(run / "observation.json", observation)
        detection, pose, target = observation_target(observation)
        localization = detection["pelvis_localization"]
        report.update(
            frame_id=observation.get("frame_id"),
            state_tick=localization["state_tick"],
            box_xyxy=detection["box_xyxy"],
            score=detection["score"],
            pelvis_position_m=localization["position_m"],
            horizontal_target_m=target.tolist(),
        )
        if args.plan:
            report["aim"] = plan(pose, target, run)
            report["planned"] = True
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError, subprocess.TimeoutExpired) as error:
        report["error"] = str(error)
    save_json(run / "result.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return int("error" in report)


if __name__ == "__main__":
    raise SystemExit(main())
