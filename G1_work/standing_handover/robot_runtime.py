"""G1 站立接管。默认只读运行，电机发布入口单独启用。"""

import argparse
from contextlib import ExitStack, closing
import copy
from functools import partial
import gc
import json
from pathlib import Path
from queue import Empty, Full, Queue
from sys import getswitchinterval, setswitchinterval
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
    command_values,
    extension_values,
    motion_switcher,
    normalize_dds_handle,
    run_folder,
)
from .remote_control import STANCE_BUTTONS, RemoteStart, RemoteStopped, button_names
from .robot_standing import (
    DRIVE_DT,
    MAX_AGE_NS,
    StandingPackage,
    StandingPlan,
    StandingRangeError,
    status_is_locked,
)
from .standing_sequence import ORIGINAL_STANCE, RESTORE_STANCE_NS, TARGET_TRANSITION, StandingSequence
from .vendor_standing import restore_vendor_control


SHADOW_SECONDS = 12.0
SHADOW_WARMUP_STEPS = 25
QUIET_NS = 8_000_000
CONTROL_THREAD_SWITCH_INTERVAL_S = 0.001
INFERENCE_TIMEOUT_NS = MAX_AGE_NS
DRIVE_PERIOD_NS = round(DRIVE_DT * 1e9)
TARGET_REPLACEMENT_NS = MAX_AGE_NS + DRIVE_PERIOD_NS


def wait_until(deadline):
    sleep(max(0, (deadline - monotonic_ns()) / 1e9))


def next_policy_tick(scheduled_ns, completed_ns, period_ns):
    return scheduled_ns + ((completed_ns - scheduled_ns) // period_ns + 1) * period_ns


def motor_target_available(now, deadline, last_write_ns, target_ns):
    if now - deadline >= MAX_AGE_NS or now - last_write_ns >= MAX_AGE_NS:
        raise RuntimeError("底层发令间隔或发送线程唤醒超过 40 毫秒")
    age = now - target_ns
    if age >= TARGET_REPLACEMENT_NS:
        raise RuntimeError("目标已过期，下一拍仍未收到新目标")
    return age < MAX_AGE_NS


def line(file, **record):
    file.write(json.dumps(record, ensure_ascii=False, default=np.ndarray.tolist) + "\n")
    file.flush()


class DriveLog:
    def __init__(self, folder, events, frames):
        self.folder = folder
        self.events = events
        self.frames = frames
        self.pending = Queue(maxsize=256)
        self.finished = Event()
        self.error = None
        self.worker = Thread(target=self._write, name="standing-log")

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, exc_type, error, traceback):
        self.finished.set()
        self.worker.join()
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

    def verified(self, result, *, original_hold=False):
        self._submit(partial(self._write_result, {"passed": True, **result}, original_hold))

    def _write_event(self, message, record):
        line(self.events, **record)
        if message is not None:
            print(message, flush=True)

    def _write_result(self, result, original_hold):
        name = "original_standing_result.json" if original_hold else "standing_result.json"
        (self.folder / name).write_text(
            json.dumps(result, ensure_ascii=False) + "\n"
        )
        line(self.events, event="standing_verified", original_hold=original_hold, **result)

    def _write(self):
        try:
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


def wait_for_remote_start(observer, folder):
    trigger = RemoteStart()
    print("等待遥控器。按住 F1 + Y 满半秒启动，短按 B 停止。", flush=True)
    with (folder / "events.jsonl").open("a") as events:
        line(events, event="remote_wait")
        while True:
            received_ns, buttons, _ = check_remote_stop(observer)
            if read_remote_start(trigger, received_ns, buttons):
                line(events, event="remote_start", received_ns=received_ns)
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
            if buttons is not None and buttons != last_buttons:
                names = button_names(buttons)
                line(
                    events, event="remote_buttons", received_ns=received_ns, keys=names
                )
                print(
                    "遥控器 " + (" + ".join(names) if names else "已松开"), flush=True
                )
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


def shadow(observer, package, folder, *, query=None, cancel_on_stop=False):
    before = query.read() if query is not None else None
    if before is not None and before["fsm_code"] == 0 and before["fsm"] != 4:
        raise RuntimeError(f"官方锁定站立状态查询返回 {before}")
    source_state, command, writers = observer.latest()
    original, state, base = package.validate_takeover_start(
        source_state, command, writers
    )
    period = round(package.dt * 1e9)
    warmup_plan = StandingPlan(package, original, state, base)
    records, errors = [], []
    torque_proposals_outside = 0
    first_delta = None
    step = 0
    with (folder / "events.jsonl").open("a") as events:
        warmup_start = deadline = monotonic_ns()
        for _ in range(SHADOW_WARMUP_STEPS):
            wait_until(deadline)
            if cancel_on_stop:
                check_remote_stop(observer)
            reading, _, _ = observer.latest()
            state, base, gyro = package.validate_state(reading)
            warmup_plan.command(0, state, base, gyro)
            deadline = max(deadline + period, monotonic_ns())
        line(
            events,
            event="shadow_warmup_finished",
            samples=SHADOW_WARMUP_STEPS,
            duration_ms=(monotonic_ns() - warmup_start) / 1e6,
        )
        source_state, command, writers = observer.latest()
        original, state, base = package.validate_takeover_start(
            source_state, command, writers
        )
        plan = StandingPlan(package, original, state, base)
        line(events, event="shadow_started", mode=before, publisher=command.handle)
        observer.reset_gap_measurement()
        start = deadline = monotonic_ns()
        while monotonic_ns() - start < SHADOW_SECONDS * 1e9:
            wait_until(deadline)
            if cancel_on_stop:
                check_remote_stop(observer)
            reading, _, _ = observer.latest()
            sample_time = monotonic_ns()
            try:
                state, base, gyro = package.validate_state(reading)
                proposed = plan.command(step, state, base, gyro)
                torque_outside = package.torque_outside(proposed, state)
                ready_at = monotonic_ns()
                if ready_at - reading.freshness_ns >= MAX_AGE_NS:
                    raise RuntimeError("目标就绪时所用的关节反馈已达到 40 毫秒")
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
                torque_proposals_outside += int(torque_outside)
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
            deadline = next_policy_tick(deadline, monotonic_ns(), period)
        gap_max_ns, gaps = observer.gap_measurement()
        after = query.read() if query is not None else None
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
    deadline_misses = int(np.count_nonzero(cycle >= INFERENCE_TIMEOUT_NS))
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
        "nominal_period_overruns": int(np.count_nonzero(cycle >= period)),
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
    def __init__(self, source):
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.pub import DataWriter
        from cyclonedds.topic import Topic
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        from unitree_sdk2py.utils.crc import CRC

        self.participant = DomainParticipant(0)
        self.topic = Topic(self.participant, "rt/lowcmd", LowCmd_)
        self.writer = DataWriter(self.participant, self.topic)
        self.handle = writer_handle(self.writer)
        self.message = copy.deepcopy(source)
        self.checker = CRC()
        self._prepared_message = None
        self._prepared_frame = None

    def send(self, frame, *, expires_ns=None):
        if self._prepared_message is not self.message or (
            frame is not self._prepared_frame and not np.array_equal(frame, self._prepared_frame)
        ):
            for motor, values in zip(self.message.motor_cmd, frame):
                motor.q, motor.dq, motor.kp, motor.kd, motor.tau = map(float, values[:5])
                motor.mode = int(values[5])
            self.message.crc = self.checker.Crc(self.message)
            self._prepared_message = self.message
            self._prepared_frame = np.array(frame, copy=True) if frame.flags.writeable else frame
        elif not frame.flags.writeable:
            self._prepared_frame = frame
        started_ns = monotonic_ns()
        if expires_ns is not None and started_ns >= expires_ns:
            return None
        self.writer.write(self.message)
        return started_ns, monotonic_ns()

    def close(self):
        self.writer = None
        self.topic = None
        self.participant = None
        self._prepared_message = None
        self._prepared_frame = None


def stop_publishing(writer, log):
    writer.close()
    log.event(event="publisher_closed")
    print(
        "电机发布端已关闭。如已申请释放，现场确认吊架承托后恢复官方运控。",
        flush=True,
    )


def wait_for_handover_inputs(observer, official_publisher):
    started_ns = monotonic_ns()
    while monotonic_ns() - started_ns < MAX_AGE_NS:
        check_remote_stop(observer)
        feedback, _, publishers = observer.latest()
        if (
            feedback is not None
            and feedback.freshness_ns >= started_ns
            and publishers.get(official_publisher, 0) >= started_ns
        ):
            return
        sleep(0.001)
    raise RuntimeError("准备结束后未及时收到新的官方指令和关节反馈")


def handover_sample_times(snapshot, official_publisher):
    feedback, _, publishers = snapshot
    return {
        "official_command_received_ns": publishers.get(official_publisher),
        "feedback_received_ns": feedback.received_ns if feedback is not None else None,
        "feedback_tick": int(feedback.message.tick) if feedback is not None else None,
    }


def official_command_time(publishers, official_publisher, own_publisher, now_ns):
    previous = publishers.get(official_publisher)
    if previous is None:
        raise RuntimeError("缺少交接前已确认的官方发布者")
    outside = [
        handle
        for handle, last in publishers.items()
        if handle not in (official_publisher, own_publisher) and now_ns - last < MAX_AGE_NS
    ]
    if outside:
        raise RuntimeError(f"观察到其他电机指令发布者 {outside}")
    return previous


def send_first_frame(
    observer, switcher, writer, package, log, *, original, commands, base
):
    official_publisher = original.handle
    stage = "pre_release_check"
    snapshot = observer.latest()
    try:
        live_state, live_command, live_publishers = snapshot
        live_values, _, _ = package.validate_takeover_start(
            live_state, live_command, live_publishers
        )
        if live_command.handle != official_publisher or not np.array_equal(
            live_values, commands
        ):
            raise RuntimeError("申请交接前官方站立指令发生变化")
        check_remote_stop(observer)
        log.check()

        stage = "release_call"
        requested_ns = monotonic_ns()
        log.event(
            event="release_request",
            time_ns=requested_ns,
            publisher=official_publisher,
            original_command=commands,
            feedback_quaternion_wxyz=tuple(live_state.message.imu_state.quaternion),
            **handover_sample_times(snapshot, official_publisher),
        )
        code, _ = switcher.ReleaseMode()
        returned_ns = monotonic_ns()
        snapshot = observer.latest()
        log.event(
            event="release_result",
            time_ns=returned_ns,
            request_to_return_ms=(returned_ns - requested_ns) / 1e6,
            code=code,
            **handover_sample_times(snapshot, official_publisher),
        )
        check_remote_stop(observer)
        if code != 0:
            raise RuntimeError(f"官方运控交接返回 {code}")

        stage = "wait_for_official_silence"
        while True:
            check_remote_stop(observer)
            snapshot = observer.latest()
            now_ns = monotonic_ns()
            if now_ns >= returned_ns + MAX_AGE_NS:
                raise RuntimeError("仍在收到官方站立指令")
            last_official_ns = official_command_time(
                snapshot[2], official_publisher, writer.handle, now_ns
            )
            if now_ns - last_official_ns >= QUIET_NS:
                break
            sleep(DRIVE_DT)
        log.event(
            event="official_command_quiet",
            time_ns=now_ns,
            **handover_sample_times(snapshot, official_publisher),
        )

        stage = "first_frame_validation"
        latest, seen, _ = snapshot
        state, current_base = package.validate_stationary(latest)
        if (
            seen is None
            or seen.handle != official_publisher
            or seen.received_ns != last_official_ns
            or seen.received_ns < live_command.received_ns
            or not np.array_equal(command_values(seen.message), commands)
            or not np.array_equal(
                extension_values(seen.message), extension_values(original.message)
            )
            or current_base[2] @ base[2] < np.cos(np.deg2rad(2.0))
        ):
            raise RuntimeError("交接时的姿态、旧指令或发送来源发生变化")
        package.validate_frame(commands, state)
        check_remote_stop(observer)
        log.check()
        sample_times = handover_sample_times(snapshot, official_publisher)
        before_send = observer.latest()
        now_ns = monotonic_ns()
        if now_ns - latest.freshness_ns > MAX_AGE_NS:
            raise RuntimeError("首帧发送前关节反馈超过 40 毫秒未更新")
        snapshot = before_send
        if official_command_time(
            snapshot[2], official_publisher, writer.handle, now_ns
        ) != last_official_ns:
            raise RuntimeError("首帧发送前官方运控重新发布底层指令")

        stage = "first_frame_write"
        log.event(event="first_motor_frame_attempt", time_ns=now_ns, **sample_times)
        write_started_ns, first_ns = writer.send(commands)
        log.event(
            event="first_motor_frame",
            message="已发送官方站立首帧，开始平滑接管并保持原站姿",
            phase=ORIGINAL_STANCE,
            time_ns=first_ns,
            send_started_ns=now_ns,
            dds_write_started_ns=write_started_ns,
            request_to_ack_ms=(returned_ns - requested_ns) / 1e6,
            old_command_silent_ms=(now_ns - last_official_ns) / 1e6,
            feedback_age_ms=(now_ns - latest.received_ns) / 1e6,
            quaternion_wxyz=tuple(latest.message.imu_state.quaternion),
            command=commands,
            **sample_times,
        )
        return first_ns, last_official_ns, state, current_base
    except (Exception, KeyboardInterrupt) as error:
        if stage == "release_call":
            snapshot = observer.latest()
        log.event(
            event="takeover_failed",
            time_ns=monotonic_ns(),
            stage=stage,
            reason=str(error) or type(error).__name__,
            **handover_sample_times(snapshot, official_publisher),
        )
        raise


def drive(observer, switcher, package, folder):
    wait_for_remote_start(observer, folder)
    snapshot = observer.latest()
    _, original, _ = snapshot
    official_publisher = original.handle if original is not None else None
    writer = None
    try:
        if any(
            gap > MAX_AGE_NS
            for _, gap in observer.gaps_since(monotonic_ns() - 5_000_000_000)
        ):
            raise RuntimeError("最近 5 秒出现超过 40 毫秒的关节反馈空档")
        if original is None:
            raise RuntimeError("缺少原站立指令")
        check_remote_stop(observer)
        writer = MotorWriter(original.message)
        snapshot = observer.latest()
        initial, original, publishers = snapshot
        commands, _, base = package.validate_takeover_start(
            initial, original, publishers
        )
        writer.message = copy.deepcopy(original.message)
    except (Exception, KeyboardInterrupt) as error:
        if writer is not None:
            writer.close()
        with (folder / "events.jsonl").open("a") as events:
            line(
                events, event="takeover_failed", time_ns=monotonic_ns(),
                stage="prepare_takeover", reason=str(error) or type(error).__name__,
                **handover_sample_times(snapshot, official_publisher),
            )
        raise
    stop = Event()
    planned = (0, commands)
    errors = []
    period = round(package.dt * 1e9)

    def infer_loop():
        nonlocal planned
        model_start_ns = model_end_ns = model_end_cpu_ns = model_caller_cpu_ns = 0
        restore_from = None

        def timed_infer(history, goal):
            nonlocal model_start_ns, model_end_ns, model_end_cpu_ns, model_caller_cpu_ns
            cpu_start_ns = thread_time_ns()
            model_start_ns = monotonic_ns()
            action = package.infer(history, goal)
            model_end_ns = monotonic_ns()
            model_end_cpu_ns = thread_time_ns()
            model_caller_cpu_ns = model_end_cpu_ns - cpu_start_ns
            return action

        deadline = monotonic_ns()
        phase = sequence.phase
        transition_trigger = RemoteStart(STANCE_BUTTONS)
        try:
            while not stop.is_set():
                scheduled_ns = deadline
                wait_until(scheduled_ns)
                wake_ns = monotonic_ns()
                if stop.is_set():
                    return
                log.check()
                reading, buttons, remote_stop_ns = observer.feedback()
                if remote_stop_ns:
                    raise RemoteStopped("收到遥控器 B 停止")
                state, base, gyro = package.validate_state(reading)
                now = monotonic_ns()
                foot_kinematics = package.geometry.separation(state[:, 0], base)
                feet_ready_ns = monotonic_ns()
                original_ready = sequence.original_result is not None
                hold_verified = sequence.hold_result is not None
                metrics = sequence.update(
                    state, base, gyro, now, foot_separation=foot_kinematics[0],
                    change_stance=read_remote_start(transition_trigger, reading.freshness_ns, buttons),
                )
                if sequence.restore_started_ns is None:
                    command = plan.command(
                        sequence.step,
                        state,
                        base,
                        gyro,
                        infer=timed_infer,
                        foot_kinematics=foot_kinematics,
                    )
                else:
                    model_start_ns = model_end_ns = monotonic_ns()
                    model_end_cpu_ns = thread_time_ns()
                    model_caller_cpu_ns = 0
                    if restore_from is None:
                        restore_from = planned[1]
                    progress = (now - sequence.restore_started_ns) / RESTORE_STANCE_NS
                    command = plan.restore_command(restore_from, progress, state)
                check_remote_stop(observer)
                command.setflags(write=False)
                ready_ns = monotonic_ns()
                target_cpu_ns = thread_time_ns() - model_end_cpu_ns
                cycle_overdue = ready_ns - scheduled_ns >= INFERENCE_TIMEOUT_NS
                feedback_expired = ready_ns - reading.freshness_ns >= MAX_AGE_NS
                target_late = ready_ns - planned[0] >= TARGET_REPLACEMENT_NS
                submitted_ns = None
                if not (cycle_overdue or feedback_expired or target_late or stop.is_set()):
                    submitted_ns = ready_ns
                    planned = (submitted_ns, command)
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
                    model_caller_cpu_ns=model_caller_cpu_ns,
                    target_processing_ns=ready_ns - model_end_ns,
                    target_processing_cpu_ns=target_cpu_ns,
                    target_ready_ns=ready_ns,
                    target_submit_ns=submitted_ns,
                    **metrics,
                )
                if cycle_overdue:
                    raise RuntimeError("真机推理周期达到或超过 40 毫秒")
                if feedback_expired:
                    raise RuntimeError("目标就绪时所用的关节反馈已达到 40 毫秒")
                if target_late:
                    raise RuntimeError("目标已过期，下一拍仍未收到新目标")
                if submitted_ns is None:
                    return
                if not original_ready and sequence.original_result is not None:
                    log.event(
                        event="original_stance_verified",
                        message="原站姿已稳定，继续保持。换姿时按住 F1 + X 满半秒。",
                        time_ns=now,
                        **sequence.original_result,
                    )
                if not hold_verified and sequence.hold_result is not None:
                    log.verified(sequence.hold_result, original_hold=True)
                if sequence.phase != phase:
                    phase = sequence.phase
                    if phase == TARGET_TRANSITION:
                        log.event(
                            event="standing_reference_selected",
                            time_ns=now,
                            reference=package.reference_name,
                        )
                    log.event(
                        event="standing_phase",
                        message=phase,
                        phase=phase,
                        time_ns=now,
                        **metrics,
                    )
                    if sequence.result is not None:
                        log.verified(sequence.result)
                deadline = next_policy_tick(scheduled_ns, monotonic_ns(), period)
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
        observer.record_drive_feedback(folder),
        (folder / "events.jsonl").open("a") as events,
        (folder / "driven_joints.jsonl").open("a") as frames,
        DriveLog(folder, events, frames) as log,
        ExitStack() as cleanup,
    ):
        # 在官方支撑期间完成回收，发布期间避免自动扫描影响推理周期。
        if gc.isenabled():
            gc.collect()
            gc.disable()
            cleanup.callback(gc.enable)
        cleanup.callback(stop_publishing, writer, log)
        wait_for_handover_inputs(observer, original.handle)
        first_ns, last_official_ns, first_state, first_base = send_first_frame(
            observer, switcher, writer, package, log,
            original=original, commands=commands, base=base,
        )
        plan = StandingPlan(package, commands, first_state, first_base)
        sequence = StandingSequence(plan)
        log.event(event="standing_phase", phase=sequence.phase, time_ns=first_ns)
        commands.setflags(write=False)
        planned = (first_ns, commands)
        worker = Thread(target=infer_loop, daemon=True)
        worker.start()
        deadline = first_ns
        last_sent = commands
        last_write_ns = last_target_ns = first_ns
        writes, skipped, max_write_gap_ns = 1, 0, 0
        try:
            while not stop.is_set():
                deadline += DRIVE_PERIOD_NS
                wait_until(deadline)
                check_remote_stop(observer)
                log.check()
                observed, _, publishers = observer.latest()
                frame_time, frame = planned
                now = monotonic_ns()
                available = motor_target_available(now, deadline, last_write_ns, frame_time)
                if any(
                    handle != writer.handle
                    and handle != original.handle
                    and now - updated < MAX_AGE_NS
                    for handle, updated in publishers.items()
                ):
                    raise RuntimeError("检测到另一个电机指令发布者")
                if publishers.get(original.handle, 0) > last_official_ns:
                    raise RuntimeError("官方运控重新发布底层指令")
                if not available:
                    if observed is None or now - observed.freshness_ns >= MAX_AGE_NS:
                        raise RuntimeError("G1 反馈超过 40 毫秒未更新")
                    skipped += 1
                    deadline = max(deadline, now)
                    continue
                state, _, _ = package.validate_state(observed)
                package.validate_frame(frame, state)
                check_remote_stop(observer)
                if stop.is_set():
                    break
                write_times = writer.send(
                    frame,
                    expires_ns=min(frame_time, observed.freshness_ns, last_write_ns, deadline) + MAX_AGE_NS,
                )
                if write_times is None:
                    skipped += 1
                    deadline = max(deadline, now)
                    continue
                write_started_ns, returned_ns = write_times
                max_write_gap_ns = max(max_write_gap_ns, write_started_ns - last_write_ns)
                last_write_ns = write_started_ns
                writes += 1
                if frame_time != last_target_ns:
                    log.event(
                        event="motor_frame_written",
                        time_ns=returned_ns,
                        dds_write_started_ns=write_started_ns,
                        target_submit_ns=frame_time,
                    )
                    last_target_ns = frame_time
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
                time_ns=monotonic_ns(),
                last_write_started_ns=last_write_ns,
                last_target_submit_ns=planned[0],
            )
            raise
        finally:
            stop.set()
            cleanup.close()
            log.event(
                event="motor_write_summary", writes=writes, expired_slots_skipped=skipped,
                max_write_gap_ms=max_write_gap_ns / 1e6,
            )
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
    if args.restore_locked:
        try:
            with closing(Observer(args.interface)) as observer:
                message = restore_vendor_control(observer, motion_switcher())
        except (RuntimeError, ValueError) as error:
            raise SystemExit(str(error)) from None
        print(message, flush=True)
        return

    kind = "drive" if args.send else "shadow"
    folder = run_folder("remote" if args.check_remote else kind)
    print(folder, flush=True)
    observer = None
    previous_switch_interval = getswitchinterval()
    try:
        if not args.check_remote:
            # 让发送、反馈和日志线程更快交还 Python 解释器给推理线程。
            setswitchinterval(CONTROL_THREAD_SWITCH_INTERVAL_S)
        observer = Observer(args.interface)
        if args.check_remote:
            if not check_remote(observer, folder):
                raise SystemExit("只读窗口内未收齐启动组合和停止键")
            return
        package = StandingPackage(args.bundle)
        package.load_model()
        if not shadow(
            observer,
            package,
            folder,
            query=None if args.send else ModeQuery(),
            cancel_on_stop=args.send,
        ):
            raise SystemExit("只读验证发现通信或推理超时，详情见本次运行记录")
        if args.send:
            drive(observer, motion_switcher(), package, folder)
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
    finally:
        if observer is not None:
            observer.close()
        setswitchinterval(previous_switch_interval)


if __name__ == "__main__":
    main()
