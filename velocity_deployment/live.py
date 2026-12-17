"""背包 G1 速度控制入口。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
from time import monotonic_ns, sleep

import numpy as np

from . import robot_runtime as rt
from .observe_robot import HERE, ModeQuery, Observer, run_folder, state_values
from .process_observer import ProcessObserver
from .remote_control import RemoteStart, RemoteStopped, VelocityCommand, button_names
from .robot_standing import MAX_AGE_NS, VelocityPackage, limit_estimated_torque
from .velocity import VelocityControl, VelocityModel, MODEL_BUTTONS
from .vendor_standing import status_is_locked

PERIOD = 20_000_000
# 实测官方停发后固件约在 386.8 ms 结束原运控并断使能；确认窗口需跨过 430 ms 临界点。
ENABLE_CLEAR_AFTER_OFFICIAL_NS = 430_000_000
ENABLE_CONFIRM_CONSECUTIVE = 3
ENABLE_CONFIRM_MIN_WINDOW_NS = 80_000_000

PHASE_PROMPTS = {
    "HOLD": "【阶段 1/5：HOLD 保持】保持吊架拉紧承托，先松开所有按键，再按 R1 + A 开始 1.4 秒姿态过渡。",
    "HANDOVER": "【阶段 2/5：HANDOVER 过渡中】约 1.4 秒平滑切到策略站姿：继续拉紧吊架承托，请勿放绳，等待自动进入 ZERO_READY。",
    "ZERO_READY": "【阶段 3/5：ZERO_READY 就绪】继续拉紧吊架承托；确认姿态平稳后，松开按键再按 R1 + Y 进入 ZERO_VEL_STAND。",
    "ZERO_VEL_STAND": "【阶段 4/5：ZERO_VEL_STAND 零速站立】现在可以平稳放绳把吊架完全松完（卸力至零拉力，不要拉扯机身），保持就近保护，等待独立站稳满 3 秒（随时短按 B 急停）。",
    "WALK": "【阶段 5/5：WALK 行走中】吊架保持微松零拉力跟行：左摇杆前推起步、右摇杆转向；按 R1 + Y 随时回零速站立，紧急情况直接短按 B 停止。",
}
RETURN_TO_STAND_PROMPT = (
    "【回到阶段 4/5：ZERO_VEL_STAND 零速站立】已制动回零速，吊架保持微松零拉力保护；"
    "站稳满 3 秒后可再次按 R1 + X 行走，如需结束请先拉紧吊架再短按 B。"
)
WALK_READY_PROMPT = (
    "【已连续稳定满 3 秒】若已确认吊架完全松完且机器人独立站稳：可先松开按键再按 R1 + X 进入 WALK（小幅推摇杆起步）；"
    "如本轮仅演练安全退出，请先拉紧吊架再短按 B。"
)


def phase_prompt(phase, previous_phase=None):
    if phase == "ZERO_VEL_STAND" and previous_phase == "WALK":
        return RETURN_TO_STAND_PROMPT
    return PHASE_PROMPTS.get(phase, phase)


def schedule(cpu, priority):
    os.sched_setaffinity(0, {cpu})
    if priority:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(priority))


def checked_remote(observer, conditioner, *, centered=False):
    received, buttons, _, axes = rt.check_remote_stop(observer)
    if buttons is None or monotonic_ns() - received > MAX_AGE_NS:
        raise RuntimeError("遥控反馈过期或缺失")
    conditioner.mapped(axes)
    if centered and max(map(abs, axes)) > conditioner.deadzone:
        raise RuntimeError("请将四轴摇杆归中")
    return received, buttons, axes


def hold_frame(package, state, gains):
    frame = package.damping_frame(state)
    frame[:, 2:4] = gains
    package.validate_frame(frame, state)
    return frame


def check_compute(start, end):
    if end - start >= PERIOD:
        raise RuntimeError(f"单拍计算超出 20 毫秒：{(end - start) / 1e6:.2f}")


def shadow(observer, query, model, folder):
    p = model.package
    if not status_is_locked(query.read()):
        raise RuntimeError("预检需要官方锁定站立 FSM=4")
    reading, source, writers = observer.latest()
    rt.check_feedback_source(reading)
    _, state, base = p.validate_takeover_start(reading, source, writers)
    hold = hold_frame(p, state, np.column_stack((p.kp, p.kd)))
    control = VelocityControl(model, hold)
    observer.reset_gap_measurement()
    begin = deadline = monotonic_ns()
    times = []
    ages = []
    while deadline - begin < 12_000_000_000:
        rt.wait_until(deadline)
        start = monotonic_ns()
        _, _, axes = checked_remote(observer, control.command, centered=True)
        sample, command, writers = observer.latest()
        rt.check_feedback_source(sample, reading.handle)
        rt.check_command_sources(writers, begin, source.handle)
        if command is None or command.handle != source.handle or start - command.received_ns > MAX_AGE_NS:
            raise RuntimeError("官方指令过期或来源变化")
        state, base, gyro = p.validate_state(sample)
        # 前两拍复演保持和接管，其后持续用零速运行同一个网络。
        key = MODEL_BUTTONS if len(times) == 1 else 0
        frame = control.step(state, base, gyro, axes, key, start)
        if len(times) == 1:
            first_blend_delta = float(np.max(np.abs(frame[:, 0] - hold[:, 0])))
            if first_blend_delta > p.config["handover_rate_rad_s"] * p.dt + 1e-8:
                raise RuntimeError("接管首个混合目标跳变")
        if not times:
            first_delta = float(np.max(np.abs(frame - hold)))
            if first_delta:
                raise RuntimeError("接管首帧跳变")
        control.submitted(frame)
        ready = monotonic_ns()
        check_compute(deadline, ready)
        times.append((ready - start) / 1e6)
        ages.append((ready - sample.received_ns) / 1e6)
        deadline += PERIOD
    rt.wait_until(deadline)
    if max(ages) > 40 or observer.gap_measurement()[0] > MAX_AGE_NS or not status_is_locked(query.read()):
        raise RuntimeError("预检末次检查发现反馈间隔或官方模式异常")
    report = dict(
        passed=True,
        model=str(model.path),
        samples=len(times),
        compute_ms_max=max(times),
        feedback_age_ms_max=max(ages),
        first_delta=first_delta,
        first_blend_delta_rad=first_blend_delta,
        official_writer=source.handle,
        feedback_writer=reading.handle,
    )
    (folder / "shadow.json").write_text(json.dumps(report, indent=2))
    print("只读预检通过", report, flush=True)
    return source.handle, reading.handle


def guarded_send(
    observer,
    writer,
    package,
    frame,
    since,
    expected,
    *,
    enabled=True,
    stop=True,
    walking_target=False,
    valid_until=None,
):
    if stop:
        rt.check_remote_stop(observer)
    reading, _, writers = observer.latest()
    rt.check_feedback_source(reading, expected)
    rt.check_command_sources(writers, since, writer.handle)
    state, _, _ = package.validate_state(reading, require_enabled=enabled)
    if not np.isin(state[:, 3], [0, 1]).all():
        raise RuntimeError("电机模式异常")
    applied = frame.copy()
    if walking_target:
        package.protect_position(applied, state)
    limit_estimated_torque(applied, state, package.torque_limits, package.config["torque_fraction"])
    package.validate_frame(applied, state)
    if stop:
        rt.check_remote_stop(observer)
    if monotonic_ns() - reading.received_ns > MAX_AGE_NS:
        raise RuntimeError("写入前反馈已过期")
    if valid_until is not None and monotonic_ns() > valid_until:
        raise RuntimeError("写入前目标或发送间隔已过期")
    writer.send(applied)
    return reading, applied


def confirm_enabled(
    observer,
    writer,
    p,
    frame,
    since,
    seed,
    *,
    official_last_ns=None,
    log=None,
):
    first, applied = guarded_send(observer, writer, p, frame, since, seed.handle, enabled=False)
    sent = last_send = monotonic_ns()
    first_modes = state_values(first.message)[:, 3]
    if log is not None:
        log.event(
            event="first_motor_frame",
            time_ns=sent,
            since_official_ms=None if official_last_ns is None else (sent - official_last_ns) / 1e6,
            feedback_tick=int(first.message.tick),
            feedback_modes_min=int(np.min(first_modes)),
            kp_max=float(np.max(applied[:, 2])),
        )
    clear_ns = sent if official_last_ns is None else max(sent, official_last_ns + ENABLE_CLEAR_AFTER_OFFICIAL_NS)
    required_streak = 1 if official_last_ns is None else ENABLE_CONFIRM_CONSECUTIVE
    deadline_ns = (
        sent + MAX_AGE_NS
        if official_last_ns is None
        else max(sent + ENABLE_CONFIRM_MIN_WINDOW_NS, clear_ns + MAX_AGE_NS)
    )
    previous = first
    streak = 0
    saw_mode_zero_dip = bool(np.any(first_modes != 1))
    last_disabled_count = int(np.sum(first_modes != 1))
    while monotonic_ns() < deadline_ns:
        rt.wait_until(last_send + rt.DRIVE_NS)
        if monotonic_ns() >= deadline_ns:
            break
        reading, _ = guarded_send(
            observer,
            writer,
            p,
            frame,
            since,
            seed.handle,
            enabled=False,
            valid_until=last_send + MAX_AGE_NS,
        )
        last_send = monotonic_ns()
        if reading.received_ns > sent and rt.feedback_advanced(reading, previous):
            previous = reading
            modes = state_values(reading.message)[:, 3]
            disabled_count = int(np.sum(modes != 1))
            last_disabled_count = disabled_count
            if disabled_count:
                saw_mode_zero_dip = True
                streak = 0
            elif reading.received_ns >= clear_ns:
                streak += 1
                if streak >= required_streak:
                    if log is not None:
                        log.event(
                            event="enabled",
                            message="【使能已确认】29 轴全部在线，即将进入 HOLD。",
                            time_ns=last_send,
                            since_official_ms=None
                            if official_last_ns is None
                            else (last_send - official_last_ns) / 1e6,
                            confirm_ms=(last_send - sent) / 1e6,
                            feedback_tick=int(reading.message.tick),
                            saw_mode_zero_dip=saw_mode_zero_dip,
                        )
                    return last_send
    if official_last_ns is None:
        raise RuntimeError("首帧后 40 毫秒内未确认 29 轴使能")
    raise RuntimeError(
        f"首帧后 40 毫秒宽限窗口内未确认 29 轴稳定使能（总耗时 {(monotonic_ns() - sent) / 1e6:.1f} ms，"
        f"末帧掉使能轴数 {last_disabled_count}/29）"
    )


def damp_exit(observer, writer, package, since, expected):
    last_sent = monotonic_ns()
    deadline = last_sent + 100_000_000
    while monotonic_ns() < deadline:
        sample = observer.latest()[0]
        state, _, _ = package.validate_state(sample)
        guarded_send(
            observer,
            writer,
            package,
            package.damping_frame(state),
            since,
            expected,
            stop=False,
            valid_until=min(deadline, last_sent + MAX_AGE_NS),
        )
        last_sent = monotonic_ns()
        sleep(0.002)


def compute_target(control, state, base, gyro, axes, buttons, start):
    return control.step(state, base, gyro, axes, buttons, start), monotonic_ns()


def drive(observer, writer, model, hold, since, expected, log, args, last_sent):
    p = model.package
    control = VelocityControl(model, hold, args.disable_strafe)
    deadline = scheduled = target_ns = last_sent
    frame = hold
    phase = "HOLD"
    displayed_phase = None
    walk_ready_notified = False
    job = None
    with ExitStack() as cleanup:
        pool = ThreadPoolExecutor(1, initializer=schedule, initargs=(13, 31))
        cleanup.callback(pool.shutdown, wait=False, cancel_futures=True)
        while True:
            rt.wait_until(deadline)
            log.check()
            _, buttons, axes = checked_remote(observer, control.command)
            now = monotonic_ns()
            completed = False
            if job is not None:
                future, due, started, feedback_ns, job_axes = job
                if future.done():
                    frame, ready = future.result()
                    check_compute(due, ready)
                    target_ns = feedback_ns
                    phase = control.phase
                    completed = True
                    job = None
                else:
                    check_compute(due, now)
            rt.validate_send_timing(log, monotonic_ns(), deadline, target_ns, last_sent)
            reading, applied = guarded_send(
                observer,
                writer,
                p,
                frame,
                since,
                expected,
                walking_target=phase in ("WALK", "ZERO_READY", "ZERO_VEL_STAND"),
                valid_until=min(target_ns, last_sent) + MAX_AGE_NS,
            )
            sent = monotonic_ns()
            rt.validate_send_timing(log, sent, deadline, target_ns, last_sent)
            last_sent = sent
            if completed:
                control.submitted(applied)
                log.frame(
                    time_ns=last_sent,
                    feedback_ns=reading.received_ns,
                    phase=phase,
                    raw_stick=job_axes,
                    target_vel_cmd=control.command.target.copy(),
                    smoothed_vel_cmd=control.command.current.copy(),
                    inference_ms=model.inference_ms if phase != "HOLD" else 0.0,
                    compute_ms=(ready - started) / 1e6,
                    command=applied,
                    state=reading.message.decoded_state_values,
                    quaternion_wxyz=reading.message.imu_state.quaternion,
                    gyro_rad_s=reading.message.imu_state.gyroscope,
                    target_feedback_ns=target_ns,
                    scheduled_ns=due,
                )
                if phase != displayed_phase:
                    log.event(
                        event="phase",
                        time_ns=last_sent,
                        message=phase_prompt(phase, displayed_phase),
                        phase=phase,
                    )
                    displayed_phase = phase
                    if phase != "ZERO_VEL_STAND":
                        walk_ready_notified = False
                if phase == "ZERO_VEL_STAND":
                    if control.stable_since is None:
                        walk_ready_notified = False
                    elif not walk_ready_notified and started - control.stable_since >= 3_000_000_000:
                        walk_ready_notified = True
                        log.event(
                            event="walk_ready",
                            time_ns=last_sent,
                            message=WALK_READY_PROMPT,
                        )
            if job is None and now >= scheduled:
                sample = observer.latest()[0]
                state, base, gyro = p.validate_state(sample)
                started = monotonic_ns()
                future = pool.submit(compute_target, control, state, base, gyro, axes, buttons, started)
                job = future, scheduled, started, sample.received_ns, axes
                scheduled = max(scheduled + PERIOD, now + PERIOD // 2)
            deadline = max(deadline + rt.DRIVE_NS, last_sent)


def execute(observer, query, model, sources, folder, args):
    p = model.package
    official, feedback = sources
    trigger = RemoteStart()
    command = VelocityCommand(p.config)
    with ExitStack() as cleanup:
        events = cleanup.enter_context((folder / "events.jsonl").open("a"))
        frames = cleanup.enter_context((folder / "driven_joints.jsonl").open("a"))
        log = cleanup.enter_context(rt.DriveLog(folder, events, frames, cpu=5))
        # 在普通调度与退出官方运控前预建并匹配发布端，不写帧不影响官方运控。
        writer = rt.MotorWriter(p.captured_mode)
        cleanup.callback(rt.stop_publishing, writer, log)
        matched = rt.wait_writer_matched(writer, minimum=2, timeout_s=1.0)
        log.event(
            event="writer_ready",
            time_ns=monotonic_ns(),
            publisher=writer.handle,
            matched_subscriptions=matched,
        )
        print(
            "【准备退出官方】发布端已就绪：请拉紧吊架承托（脚轻贴地不晃），松开所有按键、摇杆归中，然后按住 F1 + Y 满 0.5 秒退出官方运控。",
            flush=True,
        )
        while True:
            tick, buttons, _ = checked_remote(observer, command, centered=True)
            reading, source, writers = observer.latest()
            rt.check_feedback_source(reading, feedback)
            rt.check_command_sources(writers, tick - MAX_AGE_NS, official)
            if trigger.update(tick, buttons):
                break
            sleep(0.01)
        p.validate_takeover_start(reading, source, writers)
        seed = rt.release_for_takeover(observer, query, p, log, official, feedback)
        official_last_ns = observer.latest()[2].get(official)
        since = monotonic_ns() - MAX_AGE_NS
        rt.require_motion_released(query.switcher)
        now = monotonic_ns()
        log.event(
            event="mode_released_confirmed",
            time_ns=now,
            since_official_ms=None if official_last_ns is None else (now - official_last_ns) / 1e6,
        )
        reading, state, _ = rt.takeover_feedback(observer, p, since, feedback_handle=feedback)
        if not rt.feedback_advanced(reading, seed):
            raise RuntimeError("退出官方运控后反馈帧未推进")
        hold = hold_frame(p, state, np.column_stack((p.kp, p.kd)))
        schedule(8, 30)
        try:
            last_sent = confirm_enabled(
                observer,
                writer,
                p,
                hold,
                since,
                reading,
                official_last_ns=official_last_ns,
                log=log,
            )
            drive(observer, writer, model, hold, since, feedback, log, args, last_sent)
        except (RemoteStopped, KeyboardInterrupt) as error:
            reason = str(error) or "终端中断"
            log.event(
                event="operator_stop",
                time_ns=monotonic_ns(),
                message=f"【操作员停止】{reason}（退出模式：{args.exit_mode}），请立即拉紧吊架承托。",
                reason=reason,
                exit_mode=args.exit_mode,
            )
            if args.exit_mode == "damp":
                damp_exit(observer, writer, p, since, feedback)
            raise
        except Exception as error:
            log.event(
                event="drive_stopped",
                time_ns=monotonic_ns(),
                message=f"【保护停机】{error}，请立即拉紧吊架承托。",
                reason=str(error),
            )
            raise


DEFAULT_MODEL_PRESET = "2b-1k"
MODEL_PRESETS = {
    "2b-1k": HERE.parent / "checkpoint_test/velocity-fullspeed-2b-step-001000/policy_velocity.onnx",
    "2b-2k": HERE.parent / "checkpoint_test/velocity-fullspeed-2b-step-002000/policy_velocity.onnx",
    "unified-084k-5k": (
        HERE.parent / "checkpoint_test/velocity-unified-084000-omni-step-005000/policy_velocity.onnx"
    ),
}


def resolve_model_path(spec):
    text = str(spec)
    if text in MODEL_PRESETS:
        return MODEL_PRESETS[text]
    path = Path(text)
    if path.is_dir():
        candidate = path / "policy_velocity.onnx"
        if candidate.is_file():
            return candidate
    return path


def list_models():
    for name, path in MODEL_PRESETS.items():
        marker = "（默认）" if name == DEFAULT_MODEL_PRESET else ""
        status = "可用" if path.is_file() else "缺失"
        print(f"{name}{marker}: {path} [{status}]", flush=True)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    for flag in ("check-remote", "execute", "offline", "list-models"):
        modes.add_argument("--" + flag, action="store_true")
    parser.add_argument("--interface", default="enP2p1s0")
    parser.add_argument(
        "--model",
        type=resolve_model_path,
        default=MODEL_PRESETS[DEFAULT_MODEL_PRESET],
        help=f"模型预设名（{', '.join(MODEL_PRESETS)}）、检查点目录或 ONNX 路径",
    )
    parser.add_argument("--disable-strafe", action="store_true")
    parser.add_argument("--exit-mode", choices=["close", "damp"], default="close")
    return parser.parse_args(argv)


def check_remote(interface, disable_strafe):
    config = json.loads((HERE / "configs/live_limits.velocity.json").read_text())
    conditioner = VelocityCommand(config, disable_strafe)
    observer = Observer(interface, receive_command=False)
    try:
        deadline = monotonic_ns() + 2_000_000_000
        while True:
            tick, buttons, stopped, axes = observer.remote()
            now = monotonic_ns()
            if tick == 0 and now < deadline:
                sleep(0.01)
                continue
            if buttons is None or not 0 <= now - tick <= MAX_AGE_NS:
                raise RuntimeError("摇杆反馈过期或缺失")
            print(
                button_names(buttons), axes, conditioner.mapped(axes), "急停锁存", bool(stopped), flush=True
            )
            sleep(0.1)
    except KeyboardInterrupt:
        return
    finally:
        observer.state_channel.Close()


def main():
    args = arguments()
    if args.list_models:
        list_models()
        return
    if args.check_remote:
        check_remote(args.interface, args.disable_strafe)
        return
    p = VelocityPackage()
    if args.offline:
        schedule(13, 0)
        model = VelocityModel(p, args.model)
        print(f"离线验证模型 {model.path}", flush=True)
        print(model.action(np.column_stack((p.offset, np.zeros(29))), np.eye(3), np.zeros(3), np.zeros(3)))
        return
    initial_cpus = os.sched_getaffinity(0)
    with ProcessObserver(args.interface, cpu_affinity={3, 4}) as observer:
        schedule(13, 31 if args.execute else 0)
        model = VelocityModel(p, args.model)
        # 提前分配运行内存，预检计时从新的历史开始。
        model.action(np.column_stack((p.offset, np.zeros(29))), np.eye(3), np.zeros(3), np.zeros(3))
        folder = run_folder("velocity")
        query = ModeQuery()
        if args.execute and observer.feedback_priority() != 32:
            raise RuntimeError("反馈进程需要实时优先级 32")
        print(f"加载速度模型 {model.path}", flush=True)
        print(f"运行记录 {folder}", flush=True)
        print("【阶段 0/5：只读预检】正在执行 12 秒只读预检，请保持官方锁定站立（FSM=4）、吊架拉紧承托、四轴摇杆归中...", flush=True)
        try:
            sources = shadow(observer, query, model, folder)
        except Exception as error:
            report = dict(passed=False, model=str(model.path), reason=str(error))
            (folder / "shadow.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
            raise
        if args.execute:
            os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
            os.sched_setaffinity(0, initial_cpus)
            execute(observer, query, model, sources, folder, args)


if __name__ == "__main__":
    main()
