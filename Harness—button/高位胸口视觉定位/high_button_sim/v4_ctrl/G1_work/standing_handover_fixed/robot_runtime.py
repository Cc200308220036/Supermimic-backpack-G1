"""G1 站立接管。默认只读运行，电机发布入口单独启用。"""

import argparse
from contextlib import ExitStack
from functools import partial
import gc
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
import resource
import sys
from threading import Event, Thread
from time import monotonic_ns, sleep, thread_time_ns

import numpy as np

from .observe_robot import (
    COMMAND_FIELDS,
    HERE,
    NAMES,
    STATE_FIELDS,
    ModeQuery,
    Observer,
    motion_switcher,
    normalize_dds_handle,
    run_folder,
)
from .remote_control import RemoteStart, RemoteStopped, button_names
from .robot_standing import (
    DRIVE_DT,
    MAX_AGE_NS,
    StandingMotionError,
    StandingPackage,
    StandingPlan,
    StandingRangeError,
    check_stationary,
    status_is_locked,
)
from .standing_sequence import FIXED_STAND_VERIFIED, RESTORE_STANCE_NS, StandingSequence
from .vendor_standing import restore_vendor_control


SHADOW_SECONDS = 12.0
SHADOW_WARMUP_STEPS = 25
COMMAND_QUIET_NS = 1_000_000_000
RELEASE_SETTLE_TIMEOUT_NS = 3_000_000_000
LOCKED_STAND_CYCLE_NS = 30_000_000
LOCKED_SEND_PRIORITY = 30
LOCKED_TARGET_PRIORITY = 28
MOTION_TARGET_PRIORITY = 31
MOTION_LOG_PRIORITY = 20
DRIVE_NS = round(DRIVE_DT * 1e9)


def wait_until(deadline):
    sleep(max(0, (deadline - monotonic_ns()) / 1e9))


def set_locked_thread_priority(log, role, priority, *, cpu=None):
    limit, _ = resource.getrlimit(resource.RLIMIT_RTPRIO)
    if limit != resource.RLIM_INFINITY and limit < priority:
        log.event(event="standing_thread_priority", role=role, realtime=False, allowed_priority=limit)
        return None
    previous = os.sched_getscheduler(0), os.sched_getparam(0)
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
    os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(priority))
    log.event(event="standing_thread_priority", role=role, realtime=True, priority=priority)
    if cpu is not None:
        log.event(event="standing_thread_cpu", role=role, cpus=sorted(os.sched_getaffinity(0)))
    return previous


def next_locked_target_cycle(scheduled_ns, ready_ns, period_ns):
    # 给下一次目标计算留出完整的 30 毫秒，再留两个底层发送周期。
    latest_start = ready_ns + MAX_AGE_NS - LOCKED_STAND_CYCLE_NS - 2 * DRIVE_NS
    return min(max(scheduled_ns + period_ns, ready_ns), latest_start)


def validate_send_timing(log, now, deadline, target_ns, last_send_ns):
    target_age = now - target_ns
    wake_offset = now - deadline
    send_gap = None if last_send_ns is None else now - last_send_ns
    send_overdue = wake_offset > MAX_AGE_NS or (
        send_gap is not None and send_gap > MAX_AGE_NS
    )
    target_overdue = target_age > MAX_AGE_NS
    if send_overdue or target_overdue:
        log.event(event="motor_timing_rejected", time_ns=now, target_age_ms=target_age / 1e6,
                  send_lateness_ms=wake_offset / 1e6,
                  send_gap_ms=None if send_gap is None else send_gap / 1e6,
                  target_overdue=target_overdue, send_overdue=send_overdue)
        if send_overdue and target_overdue:
            raise RuntimeError("电机发送间隔和控制目标年龄均超过 40 毫秒")
        if send_overdue:
            raise RuntimeError("电机发送超过 40 毫秒未更新")
        raise RuntimeError("控制目标超过 40 毫秒未更新")


def line(file, **record):
    file.write(json.dumps(record, ensure_ascii=False, default=np.ndarray.tolist) + "\n")
    file.flush()


class DriveLog:
    def __init__(self, folder, events, frames, *, realtime=False, cpu=None):
        self.folder = folder
        self.events = events
        self.frames = frames
        self.torque_stream = None
        self.pending = Queue(maxsize=256)
        self.finished = Event()
        self.error = None
        self.realtime = realtime
        self.cpu = cpu
        self.worker = Thread(target=self._write, name="standing-log")

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, exc_type, error, traceback):
        self.finished.set()
        self.worker.join()
        if self.torque_stream is not None:
            self.torque_stream.close()
        if self.error is not None:
            if error is None:
                self.check()
            elif str(error) != self.error:
                error.add_note(self.error)

    def check(self):
        if self.error is not None:
            raise RuntimeError(self.error)

    def _submit(self, write):
        if self.error is None and not self.finished.is_set():
            try:
                self.pending.put_nowait(write)
            except Full:
                self.error = "站立日志队列已满"

    def event(self, *, message=None, **record):
        self._submit(partial(self._write_event, message, record))

    def frame(self, **record):
        self._submit(partial(line, self.frames, **record))

    def arm_torque(self, record):
        self._submit(partial(self._write_arm_torque, record))

    def _write_arm_torque(self, record):
        if self.torque_stream is None:
            from .arm_torque_log import open_log
            self.torque_stream = open_log(self.folder)
        line(self.torque_stream, **record)

    def verified(self, result):
        self._submit(partial(self._write_result, {"passed": True, **result}))

    def _write_event(self, message, record):
        line(self.events, **record)
        if message is not None:
            print(message, flush=True)

    def _write_result(self, result):
        (self.folder / "standing_result.json").write_text(
            json.dumps(result, ensure_ascii=False) + "\n"
        )
        line(self.events, event="standing_verified", **result)

    def _write(self):
        try:
            if self.realtime:
                set_locked_thread_priority(self, "log", MOTION_LOG_PRIORITY, cpu=self.cpu)
            while True:
                try:
                    write = self.pending.get(timeout=0.05)
                except Empty:
                    if self.finished.is_set():
                        return
                else:
                    write()
        except Exception as error:
            self.error = f"站立日志写入失败：{error}"


def check_remote_stop(observer):
    remote = observer.remote()
    if remote[2]:
        raise RemoteStopped("收到遥控器 B 停止")
    return remote


def read_remote_start(trigger, received_ns, buttons):
    if monotonic_ns() - received_ns > MAX_AGE_NS:
        trigger.reset()
        return False
    return trigger.update(received_ns, buttons)


def remote_button_change(received_ns, buttons, last_buttons):
    if buttons is None or buttons == last_buttons or monotonic_ns() - received_ns > MAX_AGE_NS:
        return None
    names = button_names(buttons)
    message = "遥控器收到按键 " + " + ".join(names) if names else "遥控器按键已松开"
    return message, {"event": "remote_buttons", "received_ns": received_ns, "keys": names}


def wait_for_remote_start(observer, folder, *, suspended_takeover=False):
    trigger = RemoteStart(hold_ns=0) if suspended_takeover else RemoteStart()
    last_buttons = None
    if suspended_takeover:
        print("等待遥控器。确认吊架已承托，松开遥控按键后按下 F1 + Y 退出官方运控。短按 B 停止。", flush=True)
    else:
        print("等待遥控器。按住 F1 + Y 满半秒启动，短按 B 停止。", flush=True)
    with (folder / "events.jsonl").open("a") as events:
        line(events, event="remote_wait")
        while True:
            received_ns, buttons, _ = check_remote_stop(observer)
            change = remote_button_change(received_ns, buttons, last_buttons)
            if change is not None:
                message, record = change
                line(events, **record)
                print(message, flush=True)
                last_buttons = buttons
            if read_remote_start(trigger, received_ns, buttons):
                line(events, event="remote_start", received_ns=received_ns)
                print("F1 + Y 已确认。正在进行接管检查，保持吊架承托。", flush=True)
                return
            sleep(0.01)


def check_remote(observer, folder):
    trigger = RemoteStart()
    started = stopped = False
    last_buttons = None
    window = monotonic_ns()
    print("只读按键检查。请按住 F1 + Y 满半秒，再短按 B。", flush=True)
    with (folder / "events.jsonl").open("a") as events:
        while monotonic_ns() - window < 90_000_000_000:
            received_ns, buttons, stop_ns = observer.remote()
            change = remote_button_change(received_ns, buttons, last_buttons)
            if change is not None:
                message, record = change
                line(events, **record)
                print(message, flush=True)
                last_buttons = buttons
            if not started and read_remote_start(trigger, received_ns, buttons):
                started = True
                line(events, event="remote_start", received_ns=received_ns)
                print("收到 F1 + Y 启动组合", flush=True)
            if not stopped and stop_ns > window:
                stopped = True
                line(events, event="remote_stop", received_ns=stop_ns)
                print("收到 B 停止键", flush=True)
            if started and stopped:
                return True
            sleep(0.01)
    return False


def require_motion_released(switcher):
    code, mode = switcher.CheckMode()
    if code != 0:
        raise RuntimeError(f"官方运控模式查询失败，返回码 {code}")
    if not isinstance(mode, dict) or mode.get("name") != "":
        raise RuntimeError(f"模式查询未确认官方运控已退出，返回 {mode!r}")
    return {"mode_code": code, "mode": mode}


def check_command_sources(publishers, since_ns, own_handle=None):
    foreign = [
        handle for handle, received_ns in publishers.items()
        if handle != own_handle and received_ns >= since_ns
    ]
    if foreign:
        raise RuntimeError(f"检测到其他电机指令发布者 {foreign}")


def check_feedback_source(reading, expected=None):
    if reading is None or not reading.handle:
        raise RuntimeError("关节反馈缺少发布者标识")
    if expected is not None and reading.handle != expected:
        raise RuntimeError(f"关节反馈发布者从 {expected} 变为 {reading.handle}")


def feedback_advanced(reading, previous):
    tick_delta = (int(reading.message.tick) - int(previous.message.tick)) % (1 << 32)
    return reading.received_ns > previous.received_ns and 0 < tick_delta < (1 << 31)


def release_for_takeover(observer, query, package, log, *, require_stationary=True):
    status = query.read()
    if not status_is_locked(status):
        raise RuntimeError(f"退出前需要确认官方锁定站立，读到 {status}")
    reading, command, publishers = observer.latest()
    check_feedback_source(reading)
    package.validate_takeover_start(reading, command, publishers, require_stationary=require_stationary)
    check_remote_stop(observer)
    log.check()
    log.event(event="release_request", time_ns=monotonic_ns(), publisher=command.handle)
    code, _ = query.switcher.ReleaseMode()
    returned_ns = monotonic_ns()
    log.event(event="release_result", time_ns=returned_ns, code=code)
    check_remote_stop(observer)
    if code != 0:
        raise RuntimeError(f"退出官方运控返回 {code}")

    deadline = returned_ns + 2 * MAX_AGE_NS
    while True:
        check_remote_stop(observer)
        latest, _, publishers = observer.latest()
        check_feedback_source(latest, reading.handle)
        now = monotonic_ns()
        check_command_sources(publishers, now - MAX_AGE_NS, own_handle=command.handle)
        if now - publishers[command.handle] > MAX_AGE_NS:
            log.event(event="official_command_quiet", time_ns=now,
                      official_last_received_ns=publishers[command.handle])
            return reading
        if now >= deadline:
            raise RuntimeError("退出后仍在收到官方电机指令")
        wait_until(min(deadline, now + DRIVE_NS // 4))


def shadow(
    observer, package, folder, *, query=None, released_switcher=None, reference_for=None
):
    released = released_switcher is not None
    command_since = monotonic_ns() - MAX_AGE_NS

    def read_mode():
        if released:
            return require_motion_released(released_switcher)
        return query.read() if query is not None else None

    before = read_mode()
    if (
        not released and before is not None
        and before["fsm_code"] == 0 and before["fsm"] != 4
    ):
        raise RuntimeError(f"官方锁定站立状态查询返回 {before}")
    source_state = observer.latest()[0] if released else None

    def sample():
        if released:
            check_remote_stop(observer)
        reading, _, publishers = observer.latest()
        if released:
            check_command_sources(publishers, command_since)
            check_feedback_source(reading, source_state.handle)
        return reading

    def start_plan():
        if released:
            reading = sample()
            state, base = package.validate_stationary(reading, require_enabled=False)
            return package.damping_frame(state), state, base, None
        reading, command, writers = observer.latest()
        frame, state, base = package.validate_takeover_start(reading, command, writers)
        return frame, state, base, command.handle

    if released:
        check_feedback_source(source_state)
    original, state, base, _ = start_plan()
    period = round(package.dt * 1e9)
    reference = reference_for(base) if reference_for is not None else None
    warmup_plan = StandingPlan(package, original, state, base, reference=reference)
    records, errors = [], []
    torque_proposals_outside = 0
    first_delta = None
    step = 0
    with (folder / "events.jsonl").open("a") as events:
        warmup_start = deadline = monotonic_ns()
        for _ in range(SHADOW_WARMUP_STEPS):
            wait_until(deadline)
            reading = sample()
            state, base, gyro = package.validate_state(reading, require_enabled=not released)
            warmup_plan.command(0, state, base, gyro)
            deadline = max(deadline + period, monotonic_ns())
        line(
            events,
            event="shadow_warmup_finished",
            samples=SHADOW_WARMUP_STEPS,
            duration_ms=(monotonic_ns() - warmup_start) / 1e6,
        )
        original, state, base, publisher = start_plan()
        reference = reference_for(base) if reference_for is not None else None
        plan = StandingPlan(package, original, state, base, reference=reference)
        line(events, event="shadow_started", mode=before, publisher=publisher)
        observer.reset_gap_measurement()
        start = deadline = monotonic_ns()
        while monotonic_ns() - start < SHADOW_SECONDS * 1e9:
            wait_until(deadline)
            reading = sample()
            sample_time = monotonic_ns()
            try:
                state, base, gyro = package.validate_state(reading, require_enabled=not released)
                proposed = plan.command(step, state, base, gyro)
            except (RuntimeError, AssertionError, ValueError) as error:
                errors.append(str(error))
                line(
                    events,
                    event="shadow_sample_error",
                    seconds=(monotonic_ns() - start) / 1e9,
                    detail=str(error),
                )
            else:
                if first_delta is None:
                    first_delta = float(np.abs(proposed - original).max())
                torque_proposals_outside += int(package.torque_outside(proposed, state))
                ready_at = monotonic_ns()
                records.append(
                    (
                        sample_time,
                        reading.received_ns,
                        ready_at - sample_time,
                        ready_at - deadline,
                        state,
                        base,
                        gyro,
                        proposed,
                    )
                )
                step += 1
            deadline = max(deadline + period, sample_time + period // 2)
        gap_max_ns, gaps = observer.gap_measurement()
        after = read_mode()
        if released:
            package.validate_state(sample(), require_enabled=False)
        line(events, event="shadow_finished", mode=after, samples=len(records))

    if not records:
        raise RuntimeError("机内推理未产生有效样本")
    time, received, compute, cycle, state, base, gyro, planned = [
        np.asarray(x) for x in zip(*records)
    ]
    gap_max_ms = gap_max_ns / 1e6
    np.savez_compressed(
        folder / "shadow.npz",
        joint_names=NAMES,
        command_fields=COMMAND_FIELDS,
        state_fields=STATE_FIELDS,
        time_ns=time,
        state_received_ns=received,
        compute_ns=compute,
        cycle_ns=cycle,
        state=state,
        rotation=base,
        gyro=gyro,
        planned_command=planned,
        state_gaps=np.array(gaps, dtype=np.int64).reshape(-1, 2),
    )
    deadline_misses = int(np.count_nonzero(cycle >= period))
    ready = (
        (query is None or (status_is_locked(before) and status_is_locked(after)))
        and first_delta == 0.0
        and not errors
        and gap_max_ms < MAX_AGE_NS / 1e6
        and deadline_misses == 0
    )
    report = {
        "read_only": True,
        "ready": bool(ready),
        "samples": len(records),
        "first_command_delta": first_delta,
        "feedback_age_ms_p99_max": np.quantile(
            (time - received) / 1e6, [0.99, 1]
        ).tolist(),
        "compute_ms_p99_max": np.quantile(compute / 1e6, [0.99, 1]).tolist(),
        "cycle_ms_p99_max": np.quantile(cycle / 1e6, [0.99, 1]).tolist(),
        "deadline_misses": deadline_misses,
        "observed_feedback_gap_max_ms": gap_max_ms,
        "observed_feedback_gaps_above_40ms": sum(gap > MAX_AGE_NS for _, gap in gaps),
        "while_robot_holds_official_pose_torque_proposals_outside": torque_proposals_outside,
        "errors": len(errors),
        "mode_before": before,
        "mode_after": after,
    }
    (folder / "shadow.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return ready


def writer_handle(writer):
    try:
        handle = writer.instance_handle
    except ValueError:
        from ctypes import byref

        from cyclonedds.core import DDSException
        from cyclonedds.internal import dds_c_t

        # Some Cyclone DDS bindings call int() on the ctypes scalar itself.
        value = dds_c_t.instance_handle()
        code = writer._get_instance_handle(writer._ref, byref(value))
        if code < 0:
            raise DDSException(code, "Failed to get the writer instance handle")
        handle = value.value
    handle = normalize_dds_handle(handle)
    if not handle:
        raise RuntimeError("DDS 没有返回电机指令发布者标识")
    return handle


class MotorWriter:
    def __init__(self, captured_mode):
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.pub import DataWriter
        from cyclonedds.topic import Topic
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        from unitree_sdk2py.utils.crc import CRC

        self.message = unitree_hg_msg_dds__LowCmd_()
        self.message.mode_machine, self.message.mode_pr = map(int, captured_mode)
        self.checker = CRC()
        self.encoded_frame = None
        try:
            self.participant = DomainParticipant(0)
            self.topic = Topic(self.participant, "rt/lowcmd", LowCmd_)
            self.writer = DataWriter(self.participant, self.topic)
            self.handle = writer_handle(self.writer)
        except (Exception, KeyboardInterrupt):
            self.close()
            raise

    def send(self, frame):
        if not np.array_equal(frame, self.encoded_frame):
            for motor, values in zip(self.message.motor_cmd, frame):
                motor.q, motor.dq, motor.kp, motor.kd, motor.tau = map(float, values[:5])
                motor.mode = int(values[5])
            self.message.crc = self.checker.Crc(self.message)
            self.encoded_frame = frame.copy()
        self.writer.write(self.message)

    def close(self):
        self.writer = None
        self.topic = None
        self.participant = None


def stop_publishing(writer, log):
    writer.close()
    message = "电机发布端已关闭。现场保持吊架承托，并确认控制归属。"
    log.event(event="publisher_closed", message=message)
    if log.error is not None:
        print(message, flush=True)


def takeover_feedback(
    observer, package, command_since, *, feedback_handle=None, own_handle=None, require_stationary=True
):
    check_remote_stop(observer)
    reading, _, publishers = observer.latest()
    check_command_sources(publishers, command_since, own_handle)
    check_feedback_source(reading, feedback_handle)
    state, base, gyro = package.validate_state(reading, require_enabled=False)
    if not np.isin(state[:, 3], (0, 1)).all():
        raise RuntimeError("关节反馈的启用状态应为 0 或 1")
    if require_stationary:
        check_stationary(state, gyro)
    return reading, state, base


def observe_takeover(observer, package, command_since, *, wait_for_settle):
    observed_from = monotonic_ns()
    source, _, _ = observer.latest()
    check_feedback_source(source)
    deadline = observed_from + RELEASE_SETTLE_TIMEOUT_NS
    quiet_start = None
    while True:
        now = monotonic_ns()
        try:
            reading, _, _ = takeover_feedback(
                observer, package, command_since, feedback_handle=source.handle
            )
        except StandingMotionError:
            if not wait_for_settle:
                raise
            quiet_start = None
        else:
            if quiet_start is None:
                quiet_start, initial = now, reading
            if now - quiet_start >= COMMAND_QUIET_NS and (not wait_for_settle or now <= deadline):
                break
        if wait_for_settle and now >= deadline:
            raise RuntimeError("退出后等待连续 1 秒静止到时")
        next_check = now + DRIVE_NS // 2
        if wait_for_settle:
            next_check = min(next_check, deadline)
        if quiet_start is not None:
            next_check = min(next_check, quiet_start + COMMAND_QUIET_NS)
        wait_until(next_check)

    if any(gap > MAX_AGE_NS for _, gap in observer.gaps_since(observed_from)):
        raise RuntimeError("接管观察期间关节反馈出现超过 40 毫秒的空档")
    return initial, quiet_start


def start_takeover(
    observer, switcher, package, log, cleanup, *, reference_for=None,
    wait_for_settle=False, first_frame_for=None, prepared_writer=None, release_feedback=None,
    suspended_takeover=False,
):
    if suspended_takeover and (release_feedback is None or first_frame_for is not None):
        raise ValueError("吊架下直接接管需要完成官方退出并使用阻尼首帧")
    require_stationary = not suspended_takeover
    command_since = monotonic_ns() - MAX_AGE_NS
    stage = "mode_before_observation"
    try:
        mode = require_motion_released(switcher)
        log.event(event="takeover_mode_confirmed", stage=stage, time_ns=monotonic_ns(), **mode)

        stage = "observe_feedback_and_commands"
        if release_feedback is None:
            initial, quiet_start = observe_takeover(
                observer, package, command_since, wait_for_settle=wait_for_settle
            )
        else:
            quiet_start = monotonic_ns()
            initial, _, _ = takeover_feedback(
                observer, package, command_since, feedback_handle=release_feedback.handle,
                require_stationary=require_stationary,
            )
            if not feedback_advanced(initial, release_feedback):
                raise RuntimeError("退出后没有收到新的关节反馈帧")
            if any(gap > MAX_AGE_NS for _, gap in observer.gaps_since(release_feedback.received_ns)):
                raise RuntimeError("退出运控期间关节反馈出现超过 40 毫秒的空档")

        stage = "prepare_publisher"
        log.check()
        writer = prepared_writer
        if writer is None:
            writer = MotorWriter(package.captured_mode)
            cleanup.callback(stop_publishing, writer, log)

        stage = "mode_before_first_frame"
        mode = require_motion_released(switcher)
        log.event(event="takeover_mode_confirmed", stage=stage, time_ns=monotonic_ns(), **mode)

        stage = "validate_first_frame"
        seed, state, base = takeover_feedback(
            observer, package, command_since, feedback_handle=initial.handle,
            require_stationary=require_stationary,
        )
        if not feedback_advanced(seed, initial):
            raise RuntimeError("接管观察期间关节反馈帧号未推进")
        if first_frame_for is None:
            commands = package.damping_frame(state)
        else:
            commands = first_frame_for(state, base, np.asarray(seed.message.imu_state.gyroscope))
        hold = commands.copy()
        hold[:, 2], hold[:, 3] = package.kp, package.kd
        reference = reference_for(base) if reference_for is not None else None
        plan = StandingPlan(
            package, commands, state, base, restore_frame=hold, reference=reference
        )
        log.check()
        latest, state, current_base = takeover_feedback(
            observer, package, command_since, feedback_handle=initial.handle,
            require_stationary=require_stationary,
        )
        if latest is not seed and not feedback_advanced(latest, seed):
            raise RuntimeError("首帧发送前关节反馈帧号异常")
        if current_base[2] @ base[2] < np.cos(np.deg2rad(2.0)):
            raise RuntimeError("首帧发送前骨盆倾角变化超过 2 度")
        package.validate_frame(commands, state)
        sample = {
            "feedback_publisher": latest.handle,
            "feedback_received_ns": latest.received_ns,
            "feedback_tick": int(latest.message.tick),
        }
        check_remote_stop(observer)
        observed, _, publishers = observer.latest()
        check_command_sources(publishers, command_since)
        check_feedback_source(observed, latest.handle)
        send_started_ns = monotonic_ns()
        if send_started_ns - latest.received_ns > MAX_AGE_NS:
            raise RuntimeError("首帧发送前关节反馈超过 40 毫秒未更新")

        stage = "first_frame_write"
        log.event(event="first_motor_frame_attempt", time_ns=send_started_ns, **sample)
        writer.send(commands)
        first_ns = monotonic_ns()
        log.event(
            event="first_motor_frame",
            message=("已写入阻尼首帧，等待关节反馈" if first_frame_for is None
                     else "已写入站立首帧，等待关节反馈"),
            time_ns=first_ns,
            send_started_ns=send_started_ns,
            quiet_ms=(send_started_ns - quiet_start) / 1e6 if require_stationary else None,
            command=commands,
            **sample,
        )

        stage = "confirm_enabled_feedback"
        deadline = first_ns + DRIVE_NS
        while True:
            reading, state, _ = takeover_feedback(
                observer, package, command_since,
                feedback_handle=initial.handle, own_handle=writer.handle,
                require_stationary=require_stationary,
            )
            now = monotonic_ns()
            if now - first_ns >= MAX_AGE_NS:
                raise RuntimeError("首帧写入后 40 毫秒内未收到关节全部启用的新反馈")
            if (
                reading.received_ns > first_ns
                and feedback_advanced(reading, latest)
                and np.all(state[:, 3] == 1)
            ):
                log.event(
                    event="takeover_feedback_enabled",
                    time_ns=now, feedback_tick=int(reading.message.tick),
                )
                return writer, plan, reading, command_since, now
            if now >= deadline:
                log.check()
                package.validate_frame(commands, state)
                writer.send(commands)
                deadline = now + DRIVE_NS
            wait_until(deadline)
    except (Exception, KeyboardInterrupt) as error:
        log.event(
            event="takeover_failed", stage=stage, time_ns=monotonic_ns(),
            reason=str(error) or type(error).__name__,
        )
        raise


def drive(observer, switcher, package, folder, *, alignment=None, official_query=None,
          first_frame_for=None, immediate_standing=False, target_written=None, realtime=False,
          allow_stationary_delay=None, suspended_takeover=False, thread_cpus=None, stop_event=None):
    thread_cpus = thread_cpus or {}
    if realtime:
        allowed, _ = resource.getrlimit(resource.RLIMIT_RTPRIO)
        if allowed != resource.RLIM_INFINITY and allowed < MOTION_TARGET_PRIORITY:
            raise RuntimeError(f"主动试验需要进程实时调度额度 {MOTION_TARGET_PRIORITY}")
        previous = os.sched_getscheduler(0), os.sched_getparam(0)
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(MOTION_TARGET_PRIORITY))
        os.sched_setscheduler(0, *previous)
    if immediate_standing:
        if official_query is None or alignment is None or first_frame_for is None:
            raise ValueError("直接站立需要官方运控查询和主动平衡首帧")
        print("保持吊架承托和双脚平贴地面，按 F1 + Y 退出后接入主动平衡。", flush=True)
    elif official_query is not None and not suspended_takeover:
        print("现场确认吊架已承托后，按住 F1 + Y 半秒退出官方运控并开始对齐。", flush=True)
    wait_for_remote_start(observer, folder, suspended_takeover=suspended_takeover)
    stop = Event() if stop_event is None else stop_event
    target_trigger = Event()
    target_due_ns = None
    target_requested_ns = None
    errors = []
    period = round(package.dt * 1e9)
    cycle_limit = LOCKED_STAND_CYCLE_NS if immediate_standing else period
    sender_clock = immediate_standing or realtime

    def infer_loop():
        nonlocal planned, target_due_ns
        model_start_ns = model_end_ns = 0
        restore_from = None

        def timed_infer(history, goal):
            nonlocal model_start_ns, model_end_ns
            model_start_ns = monotonic_ns()
            action = package.infer(history, goal)
            model_end_ns = monotonic_ns()
            return action

        deadline = monotonic_ns()
        phase = sequence.phase
        previous_late = False
        try:
            if immediate_standing or realtime:
                priority = MOTION_TARGET_PRIORITY if realtime else LOCKED_TARGET_PRIORITY
                set_locked_thread_priority(log, "target", priority, cpu=thread_cpus.get("target"))
            while not stop.is_set():
                if sender_clock:
                    target_trigger.wait()
                    if stop.is_set():
                        return
                    scheduled_ns = target_requested_ns
                    target_trigger.clear()
                else:
                    scheduled_ns = deadline
                    wait_until(scheduled_ns)
                wake_ns = monotonic_ns()
                wake_cpu_ns = thread_time_ns()
                if stop.is_set():
                    return
                log.check()
                check_remote_stop(observer)
                reading, _, _ = observer.latest()
                check_feedback_source(reading, initial.handle)
                state, base, gyro = package.validate_state(reading)
                now = monotonic_ns()
                foot_separation = package.geometry.separation(state[:, 0], base)
                feet_ready_ns = monotonic_ns()
                if getattr(sequence, "record_arm_torque", False):
                    log.arm_torque(sequence.read_arm_torque(reading, state, base, gyro))
                metrics = sequence.update(
                    state, base, gyro, now, foot_separation=foot_separation
                )
                if alignment is not None:
                    model_start_ns = model_end_ns = monotonic_ns()
                    command = alignment.command(state, base, gyro, now, infer=timed_infer)
                elif sequence.restore_started_ns is None:
                    command = plan.command(
                        sequence.step,
                        state,
                        base,
                        gyro,
                        infer=timed_infer,
                    )
                else:
                    model_start_ns = model_end_ns = monotonic_ns()
                    if restore_from is None:
                        restore_from = planned[1]
                    progress = (now - sequence.restore_started_ns) / RESTORE_STANCE_NS
                    command = plan.restore_command(restore_from, progress, state)
                check_remote_stop(observer)
                ready_ns = monotonic_ns()
                cycle_cpu_ns = thread_time_ns() - wake_cpu_ns
                late = ready_ns - scheduled_ns >= cycle_limit
                previous_target_ns, _, previous_phase, _ = planned
                accepted_late = (
                    late and not previous_late and allow_stationary_delay is not None
                    and previous_phase == sequence.phase
                    and ready_ns - previous_target_ns < MAX_AGE_NS
                    and ready_ns - reading.received_ns < MAX_AGE_NS
                    and allow_stationary_delay(sequence.phase, state, base, gyro)
                )
                overrun = late and not accepted_late
                if accepted_late:
                    deadline = ready_ns + period
                elif immediate_standing:
                    deadline = next_locked_target_cycle(scheduled_ns, ready_ns, period)
                else:
                    deadline = max(scheduled_ns + period, ready_ns)
                submitted_ns = None
                if not overrun and not stop.is_set():
                    submitted_ns = ready_ns
                    planned = (submitted_ns, command, sequence.phase, sequence.step)
                    previous_late = late
                log.frame(
                    phase=sequence.phase,
                    step=sequence.step,
                    time_ns=now,
                    received_ns=reading.received_ns,
                    state=state,
                    quaternion_wxyz=tuple(reading.message.imu_state.quaternion),
                    gyroscope_rad_s=gyro,
                    command=command,
                    scheduled_ns=scheduled_ns,
                    wake_offset_ns=wake_ns - scheduled_ns,
                    feedback_processing_ns=now - wake_ns,
                    foot_kinematics_ns=feet_ready_ns - now,
                    state_processing_ns=model_start_ns - wake_ns,
                    model_inference_ns=model_end_ns - model_start_ns,
                    target_processing_ns=ready_ns - model_end_ns,
                    cycle_cpu_ns=cycle_cpu_ns,
                    target_ready_ns=ready_ns,
                    target_submit_ns=submitted_ns,
                    stationary_delay_accepted=accepted_late,
                    **metrics,
                )
                if overrun:
                    log.event(event="target_cycle_overrun", phase=sequence.phase,
                              scheduled_ns=scheduled_ns, wake_offset_ns=wake_ns - scheduled_ns,
                              ready_ns=ready_ns, cycle_cpu_ns=cycle_cpu_ns)
                    raise RuntimeError(f"真机推理周期超过 {cycle_limit / 1e6:g} 毫秒")
                if submitted_ns is None:
                    return
                if sequence.phase != phase:
                    phase = sequence.phase
                    log.event(
                        event="standing_phase",
                        message=operator_prompt(phase, previous_phase) if operator_prompt is not None else phase,
                        phase=phase,
                        time_ns=now,
                        **metrics,
                    )
                    if phase == FIXED_STAND_VERIFIED:
                        log.verified(sequence.result)
                if sender_clock:
                    target_due_ns = deadline
        except RemoteStopped:
            stop.set()
        except (Exception, KeyboardInterrupt) as error:
            if isinstance(error, StandingRangeError):
                log.event(
                    event="standing_feedback_rejected",
                    source="inference",
                    phase=sequence.phase,
                    **error.feedback,
                )
            errors.append(str(error))
            stop.set()

    with (
        (folder / "events.jsonl").open("a") as events,
        (folder / "driven_joints.jsonl").open("a") as frames,
        DriveLog(folder, events, frames, realtime=realtime, cpu=thread_cpus.get("log")) as log,
        ExitStack() as cleanup,
    ):
        # 在开始发布以前完成回收，发布期间避免自动扫描影响推理周期。
        if gc.isenabled():
            gc.collect()
            gc.disable()
            cleanup.callback(gc.enable)
        prepared_writer = release_feedback = None
        if immediate_standing or realtime:
            previous_switch_interval = sys.getswitchinterval()
            sys.setswitchinterval(min(previous_switch_interval, DRIVE_DT / 2 if immediate_standing else DRIVE_DT))
            cleanup.callback(sys.setswitchinterval, previous_switch_interval)
        if immediate_standing:
            prepared_writer = MotorWriter(package.captured_mode)
            cleanup.callback(stop_publishing, prepared_writer, log)
            log.event(event="standing_writer_ready", publisher=prepared_writer.handle)
            previous_scheduler = set_locked_thread_priority(log, "send", LOCKED_SEND_PRIORITY)
            if previous_scheduler is not None:
                cleanup.callback(os.sched_setscheduler, 0, *previous_scheduler)
        if official_query is not None:
            before_release = release_for_takeover(observer, official_query, package, log,
                                                  require_stationary=not suspended_takeover)
            if immediate_standing or suspended_takeover:
                release_feedback = before_release
        writer, plan, initial, command_since, enabled_ns = start_takeover(
            observer, switcher, package, log, cleanup,
            wait_for_settle=official_query is not None,
            first_frame_for=first_frame_for,
            prepared_writer=prepared_writer,
            release_feedback=release_feedback,
            suspended_takeover=suspended_takeover,
            **({"reference_for": alignment.reference_for} if alignment is not None else {}),
        )
        if alignment is None:
            sequence = StandingSequence(plan)
        else:
            alignment.begin(plan, observer, enabled_ns)
            sequence = alignment
        operator_prompt = getattr(sequence, "operator_prompt", None)
        if operator_prompt is not None:
            log.event(event="standing_operator_ready", phase=sequence.phase,
                      message=operator_prompt(sequence.phase), time_ns=monotonic_ns())
        planned = (enabled_ns, plan.original, None, 0)
        if sender_clock:
            target_due_ns = enabled_ns
        worker = Thread(target=infer_loop, name="standing-target", daemon=True)
        worker.start()
        deadline = enabled_ns
        last_send_ns = enabled_ns if immediate_standing or realtime else None
        last_sent = plan.original
        last_written = None
        last_buttons = None
        try:
            if realtime and not immediate_standing:
                send_cpu = thread_cpus.get("send")
                if send_cpu is not None:
                    cleanup.callback(os.sched_setaffinity, 0, os.sched_getaffinity(0))
                previous_scheduler = set_locked_thread_priority(log, "send", LOCKED_SEND_PRIORITY, cpu=send_cpu)
                if previous_scheduler is None:
                    raise RuntimeError("发送线程未获得实时优先级")
                cleanup.callback(os.sched_setscheduler, 0, *previous_scheduler)
            while not stop.is_set():
                deadline += DRIVE_NS
                wait_until(deadline)
                if sender_clock and target_due_ns is not None and monotonic_ns() >= target_due_ns:
                    target_requested_ns = target_due_ns
                    target_due_ns = None
                    target_trigger.set()
                remote = check_remote_stop(observer)
                log.check()
                observed, _, publishers = observer.latest()
                now = monotonic_ns()
                if alignment is not None:
                    completed = alignment.completion(now)
                    if completed is not None:
                        log.event(event="aligned_trial_finished", message=completed, time_ns=now)
                        return
                check_command_sources(publishers, command_since, writer.handle)
                check_feedback_source(observed, initial.handle)
                state, _, _ = package.validate_state(observed)
                if alignment is not None:
                    alignment.check_feedback(state)
                frame_snapshot = planned
                frame_time, frame, frame_phase, frame_step = frame_snapshot
                package.validate_frame(frame, state)
                now = monotonic_ns()
                if now - frame_time > MAX_AGE_NS and planned is not frame_snapshot:
                    frame_time, frame, frame_phase, frame_step = planned
                    package.validate_frame(frame, state)
                    now = monotonic_ns()
                validate_send_timing(log, now, deadline, frame_time, last_send_ns)
                check_remote_stop(observer)
                if stop.is_set():
                    break
                writer.send(frame)
                sent_ns = monotonic_ns()
                if immediate_standing or realtime:
                    validate_send_timing(log, sent_ns, deadline, frame_time, last_send_ns)
                    last_send_ns = sent_ns
                if alignment is not None:
                    alignment.frame_written(frame_phase, sent_ns)
                if target_written is not None and frame_time != last_written:
                    target_written(frame_phase, frame_step, sent_ns)
                    last_written = frame_time
                if operator_prompt is not None:
                    received_ns, buttons, _ = remote
                    change = remote_button_change(received_ns, buttons, last_buttons)
                    if change is not None:
                        message, record = change
                        log.event(message=message, **record)
                        last_buttons = buttons
                last_sent = frame
                deadline = max(deadline, now)
            check_remote_stop(observer)
            raise RuntimeError(errors[0] if errors else "站立推理结束")
        except RemoteStopped:
            raise
        except (Exception, KeyboardInterrupt) as error:
            if isinstance(error, StandingRangeError):
                log.event(
                    event="standing_feedback_rejected",
                    source="motor_writer",
                    phase=sequence.phase,
                    last_sent_command=last_sent,
                    **error.feedback,
                )
            log.event(
                event="motor_loop_ended",
                reason=str(error) or type(error).__name__,
            )
            raise
        finally:
            stop.set()
            target_trigger.set()
            cleanup.close()
            worker.join(timeout=0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", required=True)
    parser.add_argument("--bundle", type=Path, default=HERE / "assets/standing.npz")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--send", action="store_true")
    mode.add_argument("--check-remote", action="store_true")
    mode.add_argument(
        "--restore-locked",
        action="store_true",
        help="恢复官方运控，由现场遥控器完成锁定站立",
    )
    args = parser.parse_args()
    kind = "drive" if args.send else "shadow"
    if args.restore_locked:
        kind = "restore"
    folder = run_folder("remote" if args.check_remote else kind)
    print(folder, flush=True)
    try:
        observer = Observer(args.interface)
        if args.check_remote:
            if not check_remote(observer, folder):
                raise SystemExit("只读窗口内未收齐启动组合和停止键")
            return
        if args.restore_locked:
            with (folder / "events.jsonl").open("a") as events:
                try:
                    message = restore_vendor_control(
                        observer,
                        motion_switcher(),
                        StandingPackage(args.bundle),
                        partial(line, events),
                    )
                except (AssertionError, RuntimeError, ValueError) as error:
                    line(events, event="restore_service_failed", reason=str(error))
                    raise SystemExit(str(error)) from None
            print(message, flush=True)
            return
        package = StandingPackage(args.bundle)
        package.load_model()
        switcher = motion_switcher() if args.send else None
        if not shadow(
            observer,
            package,
            folder,
            query=None if args.send else ModeQuery(),
            released_switcher=switcher,
        ):
            raise SystemExit("只读验证发现通信或推理超时，详情见本次运行记录")
        if args.send:
            drive(observer, switcher, package, folder)
    except RemoteStopped:
        with (folder / "events.jsonl").open("a") as events:
            line(events, event="remote_stop", received_ns=observer.remote()[2])
        print("收到 B，SuperMimic 站立程序已停止发送。", flush=True)
    except (Exception, KeyboardInterrupt) as error:
        with (folder / "events.jsonl").open("a") as events:
            line(
                events, event="runtime_ended", time_ns=monotonic_ns(),
                reason=str(error) or type(error).__name__,
            )
        raise


if __name__ == "__main__":
    main()
