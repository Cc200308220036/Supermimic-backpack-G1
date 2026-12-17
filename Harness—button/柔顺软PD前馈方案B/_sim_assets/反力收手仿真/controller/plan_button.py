"""用当次头部相机骨盆定位预览中位或高位按键规划。"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from time import monotonic


PACKAGE = Path(__file__).resolve().parent
MOTION = PACKAGE / "motion"
REFERENCES = {
    "middle": "mid_button_push_002__A484",
    "high": "high_button_push_001__A480",
}
MAX_RECEIPT_GAP_S = 0.1


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def capture(run, *, stop=None, query=None):
    query_args = [] if query is None else ["--query", query]
    stdout = run / "camera.stdout.log"
    with (run / "camera.log").open("w", encoding="utf-8") as log, stdout.open("w", encoding="utf-8") as output:
        with subprocess.Popen(
            [
                sys.executable, "-B", str(PACKAGE / "detect_round_button.py"),
                "--once", "--output-image", str(run / "frame.jpg"), *query_args,
            ],
            cwd=PACKAGE, stdout=output, stderr=log, text=True,
        ) as process:
            try:
                if stop is None:
                    process.wait(timeout=90)
                else:
                    deadline = monotonic() + 90
                    while process.poll() is None:
                        if stop.wait(0.1):
                            raise RuntimeError("视觉采集随本次遥控会话结束")
                        if monotonic() >= deadline:
                            raise RuntimeError("等待视觉采集超过 90 秒")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
    if process.returncode:
        raise RuntimeError(f"视觉进程退出，返回值 {process.returncode}。查看 {run / 'camera.log'}")
    observations = []
    for line in stdout.read_text(encoding="utf-8").splitlines():
        if line.startswith("{"):
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and "detections" in value:
                observations.append(value)
    if len(observations) != 1:
        raise RuntimeError(f"视觉进程返回 {len(observations)} 行单帧观测。查看 {stdout}")
    return observations[0]


def world_from_level(base):
    import numpy as np

    forward = base[:2, 0].copy()
    length = np.linalg.norm(forward)
    if length < 1e-6:
        raise ValueError("骨盆前向的水平投影过小")
    x, y = forward / length
    return np.array([[x, -y, 0], [y, x, 0], [0, 0, 1]])

def observation_target(observation):
    import numpy as np
    from standing_handover_fixed.geometry import rotation
    from standing_handover_fixed.observe_robot import NAMES

    if not isinstance(observation, dict) or not isinstance(observation.get("detections"), list):
        raise ValueError("单帧观测需包含候选列表")
    detections = [
        candidate for candidate in observation["detections"]
        if isinstance(candidate, dict) and candidate.get("pelvis_localization") is not None
    ]
    if not detections:
        raise ValueError("当前画面没有有效的骨盆键帽定位。查看图像与观测中的定位结果")
    if len(detections) != 1:
        raise ValueError(f"当前画面有 {len(detections)} 个有效骨盆定位。请让待规划键帽单独入镜")
    detection = detections[0]
    localization = detection["pelvis_localization"]
    body = np.asarray(localization["position_m"], dtype=float)
    if localization["coordinate_frame"] != "pelvis" or body.shape != (3,) or not np.isfinite(body).all():
        raise ValueError("骨盆坐标需要三个有限的米制数值")

    state = observation["robot_state"]
    if state is None or state["state_tick"] != localization["state_tick"]:
        raise ValueError("骨盆定位缺少与之配对的关节和姿态读数")
    image_time = datetime.fromisoformat(observation["rgb_received_at"])
    state_time = datetime.fromisoformat(state["received_at"])
    depth_time = datetime.fromisoformat(observation["depth_received_at"])
    if any(time.utcoffset() is None for time in (image_time, state_time, depth_time)):
        raise ValueError("彩色图、深度和状态接收时间需包含时区")
    gaps = (
        abs((image_time - state_time).total_seconds()),
        abs((image_time - depth_time).total_seconds()),
    )
    if max(gaps) > MAX_RECEIPT_GAP_S:
        raise ValueError("彩色图与深度或状态的接收时间相差超过 100 毫秒")

    joint_angles = np.array([state["joint_position_rad"][name] for name in NAMES], dtype=float)
    quaternion = np.asarray(state["quaternion_wxyz"], dtype=float)
    if joint_angles.shape != (len(NAMES),) or not np.isfinite(joint_angles).all():
        raise ValueError("关节位置记录无效")
    if quaternion.shape != (4,) or not 0.95 < np.linalg.norm(quaternion) < 1.05:
        raise ValueError("骨盆姿态四元数无效")
    pelvis_to_world = rotation(quaternion)
    horizontal = world_from_level(pelvis_to_world).T @ pelvis_to_world @ body
    return detection, (joint_angles, pelvis_to_world), horizontal


def vision_in_anchor(observation, anchor_pose):
    from button_deployment.__main__ import pelvis_positions

    detection, capture_pose, capture_target = observation_target(observation)
    anchor_pelvis, capture_pelvis = pelvis_positions([anchor_pose, capture_pose])
    anchor_from_capture = world_from_level(anchor_pose[1]).T @ world_from_level(capture_pose[1])
    # 双足位置固定，以同一个双足中点为原点，把采图时的键帽点换到站稳锚点。
    target = anchor_from_capture @ (capture_target + capture_pelvis) - anchor_pelvis
    camera = detection["localization"]
    return {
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
        "elapsed_ms": observation.get("inference_ms", 0),
    }


def plan(reference, pose, target, run):
    from button_deployment.__main__ import BUNDLE, LIMITS, export_reference, load_calibrated_clip
    from button_deployment.live_planner import plan_from_anchor
    from standing_handover_fixed.a483 import A483Package

    package = A483Package(BUNDLE, LIMITS)
    entry, clip, reference_pelvis = load_calibrated_clip(package, REFERENCES[reference])
    joints, aim = plan_from_anchor(entry, clip, reference_pelvis, package, pose, target)
    if not aim["within_tilt_limit"]:
        raise ValueError("参考动作的骨盆倾角超过当前现场限值")
    clip.joints = joints
    with (run / "preview_reference.npz").open("xb") as output:
        export_reference(output, package, clip, aim)
    return aim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", choices=REFERENCES, help="选择中位或高位参考，省略时只核对定位")
    parser.add_argument("--observation", type=Path, help="读取已保存的单帧观测，省略时从真机取帧")
    args = parser.parse_args()

    sys.path.insert(0, str(MOTION / "G1_work"))
    runs = PACKAGE / "runs"
    runs.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    run = Path(mkdtemp(prefix=f"{stamp}-{args.reference or 'capture'}-", dir=runs))
    report = {
        "run_dir": str(run),
        "source": "saved_observation" if args.observation else "head_camera",
        "reference": REFERENCES.get(args.reference),
        "planned": False,
    }
    try:
        observation = (
            json.loads(args.observation.read_text(encoding="utf-8"))
            if args.observation else capture(run)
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
        if args.reference:
            report["aim"] = plan(args.reference, pose, target, run)
            report["planned"] = True
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError, subprocess.TimeoutExpired) as error:
        report["error"] = str(error)
    save_json(run / "result.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return int("error" in report)


if __name__ == "__main__":
    raise SystemExit(main())
