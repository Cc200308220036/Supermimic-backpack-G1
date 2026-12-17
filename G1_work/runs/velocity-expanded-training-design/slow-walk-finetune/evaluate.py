"""用发布的速度模型在原生平地仿真复测连续升降速。"""

import argparse
import json
import os
from pathlib import Path
import re
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN.parent / "palm-comparison"))

from prepare_slow_walk import DT, FPS, Geometry, cfg, correlation, gait, heading  # noqa: E402
from train import write  # noqa: E402

HEADINGS = (0, 90, 180, 270)
MIN_SPEED = 0.15
LINE_FEEDBACK = dict(
    lateral_gain_per_s=1.1,
    heading_gain_per_s=1.3,
    lateral_limit_m_s=0.08,
    lateral_limit_fraction=0.4,
    yaw_limit_rad_s=0.20,
)
ROUTES = {
    "slow": [
        (1, 0, "站立"),
        (2, 0.15, "起步"),
        (3, 0.15, "低速保持"),
        (6, 0.50, "连续升速"),
        (3, 0.50, "高速保持"),
        (6, 0.15, "连续降速"),
        (3, 0.15, "降速后低速保持"),
        (2, 0, "减速停车"),
        (3, 0, "停稳"),
    ],
    "fast": [
        (1, 0, "站立"),
        (2, 0.50, "起步"),
        (3, 0.50, "高速保持"),
        (3, 0.15, "连续降速"),
        (3, 0.15, "低速保持"),
        (3, 0.50, "连续升速"),
        (3, 0.50, "升速后高速保持"),
        (2, 0, "减速停车"),
        (3, 0, "停稳"),
    ],
}


class StraightLineFeedback:
    def __init__(self, data, min_speed):
        self.origin = data.qpos[:2].copy()
        self.yaw = heading(data.qpos[3:7])
        self.normal = np.array([-np.sin(self.yaw), np.cos(self.yaw)])
        self.min_speed = min_speed

    def __call__(self, data, goal):
        speed, lateral, turn = goal
        if speed <= 0 or lateral != 0 or turn != 0:
            return goal
        angle = heading(data.qpos[3:7]) - self.yaw
        sine, cosine = np.sin(angle), np.cos(angle)
        error = (data.qpos[:2] - self.origin) @ self.normal
        side_limit = min(
            LINE_FEEDBACK["lateral_limit_m_s"],
            LINE_FEEDBACK["lateral_limit_fraction"] * float(speed),
        )
        side = np.clip(
            -LINE_FEEDBACK["lateral_gain_per_s"] * error, -side_limit, side_limit
        )
        yaw_limit = LINE_FEEDBACK["yaw_limit_rad_s"] * min(
            float(speed) / self.min_speed, 1.0
        )
        yaw_rate = np.clip(
            -LINE_FEEDBACK["heading_gain_per_s"] * np.arctan2(sine, cosine),
            -yaw_limit,
            yaw_limit,
        )
        return np.array(
            [
                speed * cosine + side * sine,
                np.clip(side * cosine - speed * sine, -side_limit, side_limit),
                yaw_rate,
            ],
            dtype=goal.dtype,
        )


def schedule(segments):
    speed, phase = [], []
    initial = 0.0
    for s, end, label in segments:
        ticks = round(s * FPS)
        speed.extend(np.linspace(initial, end, ticks + 1)[1:])
        phase.extend([label] * ticks)
        initial = end
    return np.column_stack((speed, np.zeros((len(speed), 2)))).astype(
        np.float32
    ), np.array(phase)


def measure(
    geo,
    result,
    names,
    poses,
    commands,
    phase,
    min_speed=MIN_SPEED,
    *,
    check_upper_body=False,
):
    n = len(poses) - 1
    commands, phase = commands[:n], phase[:n]
    vx = result.get("along_line_speed", result["velocity"][:, 0])
    avg = uniform_filter1d(vx, FPS // 2, mode="nearest")
    support = result["force"] > 10
    feet, hands, sole, tilt, gaps = geo.inspect(
        poses, True, check_upper_body=check_upper_body
    )
    yaw = np.degrees(np.unwrap(heading(poses[:, 3:7]))) - np.degrees(
        heading(poses[0, 3:7])
    )
    direction = heading(poses[0, 3:7])
    along = np.array([np.cos(direction), np.sin(direction)])
    side = np.array([-along[1], along[0]])
    lateral = (poses[:, :2] - poses[0, :2]) @ side
    move = (commands[:, 0] >= min_speed - 1e-6) & ~np.isin(phase, ("起步", "减速停车"))
    ramp = move & np.isin(phase, ("连续升速", "连续降速"))
    phases = {}
    for name in dict.fromkeys(phase):
        where = phase == name
        values = vx[where]
        central = where & (np.cumsum(where) > FPS) if "保持" in name else where
        phases[name] = dict(
            target_mean_m_s=float(commands[central, 0].mean())
            if central.any()
            else None,
            actual_mean_m_s=float(vx[central].mean()) if central.any() else None,
            mean_abs_error_m_s=float(np.abs(avg[where] - commands[where, 0]).mean()),
            samples=len(values),
        )
    landed = []
    latest = np.full(2, -np.inf)
    progress = feet[1:, :, :2] @ along
    for i, foot in np.argwhere((~support[:-1]) & support[1:] & move[1:, None]):
        if i + 2 >= n or not support[i + 2, foot]:
            continue
        distance = progress[i + 1, foot]
        if distance - latest[foot] >= 0.025 and (not landed or landed[-1][1] != foot):
            landed.append((int(i + 1), int(foot)))
            latest[foot] = distance
    swing = [sole[1:, s][move & ~support[:, s]] for s in range(2)]
    settled = (
        (np.linalg.norm(result["velocity"][-FPS:, :2], axis=-1) < 0.05)
        & (abs(result["velocity"][-FPS:, 2]) < 0.10)
        & support[-FPS:].all(1)
    )
    arm_ids = [names.index(f"{s}_shoulder_pitch_joint") + 7 for s in ("left", "right")]
    return dict(
        completed=not result["fell"],
        completed_s=n * DT,
        forward_progress_m=float((poses[-1, :2] - poses[0, :2]) @ along),
        ramp_speed_mae_m_s=float(abs(avg[ramp] - commands[ramp, 0]).mean())
        if ramp.any()
        else None,
        speed_mae_m_s=float(abs(avg[move] - commands[move, 0]).mean())
        if move.any()
        else None,
        raw_speed_mae_m_s=float(abs(vx[move] - commands[move, 0]).mean())
        if move.any()
        else None,
        lateral_end_m=float(lateral[n]),
        lateral_max_abs_m=float(abs(lateral).max()),
        yaw_net_deg=float(yaw[-1]),
        yaw_max_abs_deg=float(abs(yaw).max()),
        torso_max_tilt_deg=float(tilt[1:][move].max()) if move.any() else None,
        tilt_pelvis_min_m=float(poses[:, 2].min()),
        support_slip_mean_m_s=float(result["slip"][move].mean())
        if move.any()
        else None,
        flight_fraction=float((support[move].sum(1) == 0).mean())
        if move.any()
        else None,
        alternating_landings=[sum(foot == s for _, foot in landed) for s in range(2)],
        landing_frames=landed,
        swing_height_p90_mm=[
            float(1000 * np.percentile(s, 90)) if len(s) else None for s in swing
        ],
        **{
            ("hand_to_body_min_mm" if check_upper_body else "hand_to_leg_min_mm"): (
                1000 * gaps.min(0)
            ).tolist()
        },
        arm_opposite_correlation=correlation(feet[1:], hands[1:], poses[1:], move)
        if move.sum() >= FPS
        else None,
        shoulder_pitch_range_deg=np.degrees(
            np.ptp(np.percentile(poses[1:, arm_ids][move], [5, 95], axis=0), axis=0)
        ).tolist()
        if move.any()
        else None,
        settled_last_s=bool(not result["fell"] and settled.all()),
        phases=phases,
    )


def run(
    checkpoint,
    label,
    output_root=RUN / "evaluation",
    min_speed=MIN_SPEED,
    *,
    line_feedback=False,
    along_line_speed=False,
    routes=ROUTES,
    check_upper_body=False,
):
    model, controller, feet = gait.scene()
    names = controller.layout["joint_names"]
    geometry = Geometry(names)
    mapping = np.r_[np.arange(7), controller.qpos]
    deployment = onnx.load(str(checkpoint / "policy_velocity.onnx"))
    info = {p.key: p.value for p in deployment.metadata_props}
    if (
        info.get("velocity_coordinates") != "heading_xy_world_yaw"
        or info.get("joint_names", "").split(",") != names
    ):
        raise ValueError("速度指令坐标或关节顺序与评测模型不同")
    network = ReferenceEvaluator(deployment)
    output = output_root / label
    output.mkdir(parents=True, exist_ok=True)
    report = dict(
        checkpoint=str(checkpoint),
        label=label,
        min_target_m_s=min_speed,
        max_target_m_s=0.50,
        speed_frame="start_heading" if along_line_speed else "body_heading",
        line_feedback=LINE_FEEDBACK if line_feedback else None,
        cases=[],
    )
    for route, segments in routes.items():
        goal, phase = schedule(
            [
                (
                    duration,
                    min_speed if routes is ROUTES and speed == MIN_SPEED else speed,
                    name,
                )
                for duration, speed, name in segments
            ]
        )
        for direction in HEADINGS:
            with np.load(cfg["inputs"]["standing_pose"]) as stance:
                start = gait.load_start(model, controller, stance, 0, False)
            turn = Rotation.from_euler("z", direction, degrees=True)
            orientation = Rotation.from_quat(start.qpos[3:7], scalar_first=True)
            start.qpos[3:7] = (turn * orientation).as_quat(scalar_first=True)
            mujoco.mj_forward(model, start)
            feedback = StraightLineFeedback(start, min_speed) if line_feedback else None
            result = gait.run(
                model, controller, feet, start, network, goal, command_filter=feedback
            )
            poses = result["qpos"][:, mapping]
            if along_line_speed:
                yaw = heading(poses[1:, 3:7]) - heading(poses[0, 3:7])
                vx, vy = result["velocity"][:, :2].T
                result["along_line_speed"] = vx * np.cos(yaw) - vy * np.sin(yaw)
                result.setdefault("applied_commands", goal[: len(vx)])
            metrics = measure(
                geometry,
                result,
                names,
                poses,
                goal,
                phase,
                min_speed,
                check_upper_body=check_upper_body,
            )
            report["cases"].append(dict(case=route, heading_deg=direction, **metrics))
            np.savez_compressed(
                output / f"{route}-{direction}.npz",
                **result,
                commands=goal,
                phase=phase,
            )
            write(output / "metrics.json", report)
            print(
                label,
                route,
                direction,
                metrics["completed"],
                metrics["ramp_speed_mae_m_s"],
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("label")
    parser.add_argument("--output", type=Path, default=RUN / "evaluation")
    parser.add_argument("--min-speed", type=float, default=MIN_SPEED)
    parser.add_argument(
        "--routes", type=Path, help="额外的评测路线表 JSON，速度按表中原值执行"
    )
    parser.add_argument(
        "--check-upper-body",
        action="store_true",
        help="同时检查髋腿、躯干、背包和另一只手",
    )
    parser.add_argument(
        "--compare-line-feedback",
        action="store_true",
        help="同一权重分别评测反馈关闭和开启",
    )
    args = parser.parse_args()
    if not 0 < args.min_speed < 0.50:
        parser.error("最低行走速度须在 0 和 0.50 米/秒之间")
    options = dict(check_upper_body=args.check_upper_body)
    if args.routes is not None:
        routes = json.loads(args.routes.read_text())
        if not routes or any(
            not re.fullmatch(r"[a-zA-Z0-9_-]+", name)
            or not segments
            or any(
                duration < DT or not 0 <= speed <= 0.50
                for duration, speed, _ in segments
            )
            for name, segments in routes.items()
        ):
            parser.error("路线需要有效名称、时长和 0～0.50 米/秒的速度")
        options["routes"] = routes
    if args.compare_line_feedback:
        for enabled, suffix in ((False, "off"), (True, "on")):
            run(
                args.checkpoint,
                f"{args.label}-{suffix}",
                args.output,
                args.min_speed,
                line_feedback=enabled,
                along_line_speed=True,
                **options,
            )
    else:
        run(args.checkpoint, args.label, args.output, args.min_speed, **options)
