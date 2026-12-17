"""高位按键（A480 + ReferencePush + 胸口相机 SAM 3）的机上只读预检与遥控入口。

默认采用真机与仿真双验证通过的 RL 驱动撤离 + 在线空推反力零偏标定架构：
  - 全程保持 SuperMimic 训练软 PD（match_right_arm_gains=True）
  - 统一末端 TCP 为 right_middle_fingertip
  - 抬手/前推/撤离全程由全身 RL 策略主导（approach_gravity_scale=0.0, retreat_gravity_scale=0.0,
    rl_retreat=True），撤离段叠加平滑 7 轴速度/加速度限幅、肩俯仰过顶下限保护与有界高度保持（±3 Nm）
  - 前推空程自动标定自由空间反力零偏（hand_gap > 35 mm），消除真机高位重力/摩擦偏置导致的空推误触发
  - 默认净反力触发阈值 12 N（可通过 --stop-force-n 调整）
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import partial
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import mkdtemp
from threading import Event
from time import perf_counter

import numpy as np

from high_vision_worker import warm_high_vision_worker
from plan_high_button import MOTION, PACKAGE, REFERENCES, save_json


def capture_for_operator(capture, planner, anchor_pose, folder: Path, *, stop):
    try:
        folder.mkdir(parents=True)
        observation = capture(folder / "frame.jpg", stop=stop)
        save_json(folder / "observation.json", observation)
        if stop.is_set():
            raise RuntimeError("本次遥控会话已停止")
        anchor_q, anchor_base = anchor_pose
        info = planner.anchor_observation(anchor_q, anchor_base, observation)
        info["observation_dir"] = str(folder)
        save_json(folder / "target.json", info)
        return info
    except (OSError, KeyError, TypeError) as error:
        raise RuntimeError(str(error)) from error


def replay_preflight(
    package,
    base_clip,
    planned_joints: np.ndarray,
    press_payload: dict,
    *,
    stop_force_n: float,
    approach_gravity_scale: float,
    retreat_gravity_scale: float,
) -> dict:
    """上机前离线 404 帧全周期指令自检：核对训练软 PD、单拍耗时、切换首帧速度与软限位。"""
    from button_deployment.high_control import HighReferencePush
    from standing_handover_fixed import a483
    from standing_handover_fixed.a483_reach import RIGHT_ARM_JOINTS
    from standing_handover_fixed.press_force import PushReaction
    from standing_handover_fixed.press_profile import PressGeometry
    from standing_handover_fixed.robot_standing import StandingPlan

    n = len(a483.NAMES)
    left_arm = a483.LEFT_ARM_JOINTS
    right_arm = a483.PRESS_ARM_JOINTS
    kp_match = bool(np.allclose(package.motor.kp[right_arm], package.motor.kp[left_arm], atol=1e-9))
    kd_match = bool(np.allclose(package.motor.kd[right_arm], package.motor.kd[left_arm], atol=1e-9))
    if not (kp_match and kd_match):
        raise RuntimeError("右臂 7 轴训练软 PD 未严格对齐左臂")

    replay_clip = a483.ActionReference.from_arrays(
        package,
        base_clip.original_joints,
        base_clip.orientations,
        base_clip.root_positions,
        play_arm_damping=base_clip.play_arm_damping,
    )
    replay_clip.joints = planned_joints.copy()
    anchor_q = replay_clip.original_joints[0, :n].copy()
    anchor_base = replay_clip.orientations[0].copy()
    replay_clip.aligned = replay_clip.heading_for(anchor_base) @ replay_clip.orientations

    kp_stand, kd_stand = package.motor.kp.copy(), package.motor.kd.copy()
    init_cmd = np.column_stack(
        (anchor_q, np.zeros(n), kp_stand, kd_stand, np.zeros(n), np.ones(n))
    )
    anchor_state = np.column_stack((anchor_q, np.zeros(n), np.zeros(n)))
    trial = a483.A483Trial(
        package, replay_clip, repeat=False, live_target=False, recompute_arm=True, record_arm_torque=True
    )
    trial.stop_force_n = float(stop_force_n)
    plan = StandingPlan(package, init_cmd, anchor_state, anchor_base, reference=trial.reference_for(anchor_base))
    trial.begin(plan, None, 0)
    trial.handover_ns = 0
    trial.plan.reference = replay_clip
    trial.phase = a483.PLAY
    trial.step = 0
    trial.clip.frame = 0
    package.motor.previous = anchor_q.copy()

    geometry = PressGeometry.load()
    estimator = PushReaction(geometry.model)
    high_press = HighReferencePush(
        press_payload,
        len(replay_clip.joints),
        package.motor,
        float(stop_force_n),
        reference_arm=replay_clip.original_joints[:, RIGHT_ARM_JOINTS],
        return_gravity=None,
        geometry=geometry,
        estimator=estimator,
        full_arm_gravity=False,
        joints=planned_joints,
        package=package,
        gravity_ff_scale=approach_gravity_scale,
        gravity_ff_retreat=retreat_gravity_scale,
    )
    trial._play_press = high_press

    # 预热模型历史观测缓冲区与 motor.previous（模拟真实 R1+Y 站稳后切入 PLAY 首帧）
    gyro = np.zeros(3, dtype=float)
    stand_ref = trial.reference_for(anchor_base)
    stand_prev = anchor_q.copy()
    for _ in range(10):
        trial.plan.control.observe(anchor_q, np.zeros(n), anchor_base, gyro)
        raw_stand = trial.plan.control.target(stand_ref, anchor_base, package.infer)
        stand_prev, _ = package.motor.update(
            raw_stand, anchor_q, np.zeros(n), gains=(kp_stand, kd_stand)
        )

    times_ms = []
    max_soft_violation = 0.0
    max_ff_arm = np.zeros(7, dtype=float)
    max_grav_arm = np.zeros(7, dtype=float)
    first_frame_speed = None
    dt = package.dt
    arm_q_sim = anchor_q[RIGHT_ARM_JOINTS].copy()
    arm_dq_sim = np.zeros(len(RIGHT_ARM_JOINTS), dtype=float)

    # 全 404 帧离线回放（并在 press_frame+10 模拟触键到达反力，同步覆盖撤离段实时重力前馈路径）
    release_test_frame = int(high_press.first) + 10
    for step in range(len(replay_clip.joints)):
        trial.step = step
        replay_clip.frame = step
        q_sim = planned_joints[step, :n].copy()
        dq_sim = planned_joints[step, n:].copy()
        q_sim[RIGHT_ARM_JOINTS] = arm_q_sim
        dq_sim[RIGHT_ARM_JOINTS] = arm_dq_sim
        base = replay_clip.aligned[step]
        state = np.column_stack((q_sim, dq_sim, np.zeros(n)))
        now_ns = (step + 1) * int(round(dt * 1e9))

        if step == release_test_frame and not high_press.released:
            high_press.take_sample(step, float(stop_force_n) + 1.0, now_ns, hand_gap_m=0.005)
            high_press.released = True
            high_press.trigger_reason = "离线预检模拟到达反力"
            high_press.trigger = (now_ns, step + 1, float(stop_force_n))
        else:
            high_press.waiting_for(step, q_sim, base)

        t0 = perf_counter()
        cmd = trial.command(state, base, gyro, now_ns, infer=package.infer)
        elapsed_ms = (perf_counter() - t0) * 1000.0
        times_ms.append(elapsed_ms)

        if step == 0:
            first_frame_speed = float(np.max(np.abs(cmd[:, 0] - stand_prev)) / dt)

        package.validate_frame(cmd, state)
        lo_v = np.maximum(0.0, package.soft_limits[:, 0] - cmd[:, 0])
        hi_v = np.maximum(0.0, cmd[:, 0] - package.soft_limits[:, 1])
        max_soft_violation = max(max_soft_violation, float(max(lo_v.max(), hi_v.max())))
        max_ff_arm = np.maximum(max_ff_arm, np.abs(cmd[RIGHT_ARM_JOINTS, 4]))
        max_grav_arm = np.maximum(max_grav_arm, np.abs(high_press.last_gravity_ff_nm))

        # 一阶平滑跟踪右臂指令角，模拟闭环电机响应
        next_arm = arm_q_sim + 0.65 * (cmd[RIGHT_ARM_JOINTS, 0] - arm_q_sim)
        arm_dq_sim = (next_arm - arm_q_sim) / dt
        arm_q_sim = next_arm

    arr_ms = np.asarray(times_ms, dtype=float)
    return {
        "frames_replayed": len(times_ms),
        "right_arm_strict_match_left_soft_pd": True,
        "right_arm_kp_nm_per_rad": [round(float(v), 3) for v in package.motor.kp[right_arm]],
        "right_arm_kd_nm_s_per_rad": [round(float(v), 3) for v in package.motor.kd[right_arm]],
        "approach_gravity_scale": float(approach_gravity_scale),
        "retreat_gravity_scale": float(retreat_gravity_scale),
        "rl_retreat": bool(high_press.rl_retreat),
        "first_frame_switch_speed_rad_s": round(float(first_frame_speed or 0.0), 4),
        "max_target_speed_limit_rad_s": float(package.motor.target_speed),
        "max_soft_limit_violation_rad": float(max_soft_violation),
        "max_abs_retreat_gravity_ff_nm": [round(float(v), 3) for v in max_grav_arm],
        "max_abs_motor_ff_nm": [round(float(v), 3) for v in max_ff_arm],
        "command_compute_ms_p50_p99_max": [
            round(float(np.percentile(arr_ms, 50)), 3),
            round(float(np.percentile(arr_ms, 99)), 3),
            round(float(np.max(arr_ms)), 3),
        ],
        "passed": bool(
            max_soft_violation == 0.0
            and float(np.percentile(arr_ms, 99)) < 15.0
            and float(first_frame_speed or 0.0) <= float(package.motor.target_speed) + 1e-6
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="预检通过后等待操作员按遥控器接管")
    mode.add_argument("--realtime-preflight", action="store_true", help="按现场 SCHED_FIFO 实时调度做只读预检（不下发电机指令）")
    parser.add_argument("--stop-force-n", type=float, default=12.0, help="高位按键 X 向收手反力阈值（牛，默认 12）")
    parser.add_argument("--approach-gravity-scale", type=float, default=0.0,
                        help="抬手/前推段实时 7 轴重力前馈比例（默认 0.0，避免与 RL 策略双重补偿）")
    parser.add_argument("--retreat-gravity-scale", type=float, default=0.0,
                        help="撤离段可选实时 7 轴重力前馈比例（默认 0.0 = 纯 RL 驱动撤离，避免与 RL 重力偏置叠加）")
    parser.add_argument("--query", default="blue button", help="胸口相机 SAM 3 提示词（默认 blue button）")
    parser.add_argument("--offset-mm", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("DX", "DY", "DZ"),
                        help="胸口水平骨盆系可选常数偏置补偿（毫米）")
    parser.add_argument("--torque-sample-seconds", type=float, help="仅订阅并保存指定秒数的右臂原始反馈")
    args = parser.parse_args()

    if not isfinite(args.stop_force_n) or args.stop_force_n <= 0:
        parser.error("--stop-force-n 需要有限正数")
    if not (0.0 <= args.approach_gravity_scale <= 1.0 and 0.0 <= args.retreat_gravity_scale <= 1.0):
        parser.error("重力前馈比例应在 [0.0, 1.0] 范围内")
    if args.torque_sample_seconds is not None:
        if args.execute or args.realtime_preflight or not isfinite(args.torque_sample_seconds) or args.torque_sample_seconds <= 0:
            parser.error("--torque-sample-seconds 用于独立只读采样，时长应为有限正数")

    sys.path.insert(0, str(MOTION / "G1_work"))
    from button_deployment.__main__ import BUNDLE, LIMITS, MODEL
    from button_deployment.live_planner import (
        INPUT_CPU,
        PLANNER_CPUS,
        LiveTargetCoordinator,
        LiveTargetPlanner,
        control_affinity_guard,
    )
    from detect_high_button import ROBOT_STATE_INTERFACE
    from standing_handover_fixed import a483

    runs = PACKAGE / "runs"
    runs.mkdir(exist_ok=True)
    if args.torque_sample_seconds is not None:
        from standing_handover_fixed.arm_torque_log import capture_only
        return capture_only(ROBOT_STATE_INTERFACE, args.torque_sample_seconds, runs)

    run = Path(mkdtemp(prefix="high-remote-", dir=runs))
    reference = REFERENCES["high"]
    offset_m = tuple(v / 1000.0 for v in args.offset_mm)
    summary = {
        "run_dir": str(run),
        "reference": reference,
        "camera": "chest_camera",
        "query": args.query,
        "offset_mm": list(args.offset_mm),
        "execute": args.execute,
        "realtime_preflight": args.realtime_preflight,
        "stop_force_n": args.stop_force_n,
        "approach_gravity_scale": args.approach_gravity_scale,
        "retreat_gravity_scale": args.retreat_gravity_scale,
        "match_right_arm_gains": True,
        "reference_push": True,
        "rl_retreat": True,
    }
    print(f"本次记录 {run}", flush=True)

    try:
        with LiveTargetPlanner(
            reference,
            LIMITS,
            cpu_affinity=PLANNER_CPUS,
            gravity_feedforward=False,
            recompute_arm=True,
            match_right_arm_gains=True,
            reference_push=True,
            approach_gravity_scale=args.approach_gravity_scale,
            retreat_gravity_scale=args.retreat_gravity_scale,
        ) as planner:
            package = a483.A483Package(BUNDLE, LIMITS, match_right_arm_gains=True)
            base_clip = planner.base_clip(package)
            trial = a483.A483Trial(
                package,
                base_clip,
                repeat=args.execute,
                live_target=True,
                recompute_arm=True,
                record_arm_torque=True,
                return_gravity=None,
            )
            trial.stop_force_n = args.stop_force_n
            stop_event = Event()

            @contextmanager
            def operator_context(folder: Path):
                print(
                    f"正在预热胸口相机 SAM 3（query='{args.query}', "
                    f"retreat_grav={args.retreat_gravity_scale:g}, stop_force={args.stop_force_n:g} N）...",
                    flush=True,
                )
                with warm_high_vision_worker(
                    folder,
                    PLANNER_CPUS,
                    query=args.query,
                    offset_m=offset_m,
                    interface=ROBOT_STATE_INTERFACE,
                ) as capture:
                    with LiveTargetCoordinator(
                        trial,
                        planner,
                        reference_name=reference,
                        input_cpu=INPUT_CPU,
                        log_path=folder / "live_targets.jsonl",
                        vision_dir=folder / "live_vision",
                        vision_capture=partial(capture_for_operator, capture, planner),
                        stop_event=stop_event,
                    ):
                        yield

            # 1. 非实时阶段先规划标定高位键位 (0.44, -0.04, 0.522) 用于离线 404 帧指令回放自检
            replay_clip = planner.base_clip(package)
            calibrated_target = np.asarray(planner.worker_info["calibrated_target_m"], dtype=float)
            replay_joints, replay_aim = planner.plan(
                replay_clip.original_joints[0, : len(a483.NAMES)],
                replay_clip.orientations[0],
                calibrated_target,
            )
            replay_press = replay_aim.pop("_press_profile", None)
            if replay_press is None:
                raise RuntimeError("离线预检未能生成高位重算右臂轨迹 _press_profile")

            with control_affinity_guard():
                package.load_robot_model(MODEL)
                with a483.preflight_schedule(realtime=args.realtime_preflight):
                    summary["motion_replay"] = replay_preflight(
                        package,
                        replay_clip,
                        replay_joints,
                        replay_press,
                        stop_force_n=args.stop_force_n,
                        approach_gravity_scale=args.approach_gravity_scale,
                        retreat_gravity_scale=args.retreat_gravity_scale,
                    )
                save_json(run / "motion_replay.json", summary["motion_replay"])
                if not summary["motion_replay"]["passed"]:
                    raise RuntimeError("高位 404 帧离线回放预检未通过，查看 motion_replay.json")
                print(
                    f"离线 404 帧指令回放通过：单拍耗时 p50/p99/max="
                    f"{summary['motion_replay']['command_compute_ms_p50_p99_max']} ms，"
                    f"首帧切换速度 {summary['motion_replay']['first_frame_switch_speed_rad_s']} rad/s。",
                    flush=True,
                )

                a483.run_trial(
                    package,
                    trial,
                    MODEL,
                    ROBOT_STATE_INTERFACE,
                    execute=args.execute,
                    realtime_preflight=args.realtime_preflight,
                    output_folder=run,
                    drive_context=operator_context if args.execute else None,
                    stop_event=stop_event,
                )
    except (AssertionError, OSError, RuntimeError, SystemExit, ValueError) as error:
        summary["error"] = str(error)

    shadow = run / "shadow.json"
    summary["robot_preflight_ready"] = shadow.is_file() and json.loads(shadow.read_text()).get("ready", False)
    save_json(run / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return int(not summary["robot_preflight_ready"] or "error" in summary)


if __name__ == "__main__":
    raise SystemExit(main())
