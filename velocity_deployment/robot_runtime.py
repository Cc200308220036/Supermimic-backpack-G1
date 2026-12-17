from functools import partial
from queue import Queue, Empty, Full
from threading import Event, Thread
import os
import json
import numpy as np
from time import monotonic_ns, sleep
from .observe_robot import normalize_dds_handle
from .remote_control import RemoteStopped
from .robot_standing import MAX_AGE_NS, check_stationary
from .vendor_standing import status_is_locked

DRIVE_NS = 2_000_000


def wait_until(deadline):
    sleep(max(0, (deadline - monotonic_ns()) / 1e9))


def validate_send_timing(log, now, deadline, target_ns, last_send_ns):
    target_age = now - target_ns
    wake_offset = now - deadline
    send_gap = None if last_send_ns is None else now - last_send_ns
    send_overdue = wake_offset > MAX_AGE_NS or (send_gap is not None and send_gap > MAX_AGE_NS)
    target_overdue = target_age > MAX_AGE_NS
    if send_overdue or target_overdue:
        log.event(
            event="motor_timing_rejected",
            time_ns=now,
            target_age_ms=target_age / 1e6,
            send_lateness_ms=wake_offset / 1e6,
            send_gap_ms=None if send_gap is None else send_gap / 1e6,
            target_overdue=target_overdue,
            send_overdue=send_overdue,
        )
        if send_overdue and target_overdue:
            raise RuntimeError("电机发送间隔和控制目标年龄均超过 40 毫秒")
        if send_overdue:
            raise RuntimeError("电机发送超过 40 毫秒未更新")
        raise RuntimeError("控制目标超过 40 毫秒未更新")


def line(file, **record):
    file.write(json.dumps(record, ensure_ascii=False, default=np.ndarray.tolist) + "\n")
    file.flush()


class DriveLog:
    def __init__(self, folder, events, frames, *, cpu=None):
        self.folder = folder
        self.events = events
        self.frames = frames
        self.pending = Queue(maxsize=256)
        self.finished = Event()
        self.error = None
        self.cpu = cpu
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

    def _write_event(self, message, record):
        line(self.events, **record)
        if message is not None:
            print(message, flush=True)

    def _write(self):
        try:
            if self.cpu is not None:
                os.sched_setaffinity(0, {self.cpu})
                os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(20))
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


def require_motion_released(switcher):
    code, mode = switcher.CheckMode()
    if code != 0:
        raise RuntimeError(f"官方运控模式查询失败，返回码 {code}")
    if not isinstance(mode, dict) or mode.get("name") != "":
        raise RuntimeError(f"模式查询未确认官方运控已退出，返回 {mode!r}")
    return {"mode_code": code, "mode": mode}


def check_command_sources(publishers, since_ns, own_handle=None):
    foreign = [
        handle
        for handle, received_ns in publishers.items()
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


def release_for_takeover(observer, query, package, log, official, expected, *, require_stationary=True):
    status = query.read()
    if not status_is_locked(status):
        raise RuntimeError(f"退出前需要确认官方锁定站立，读到 {status}")
    reading, command, publishers = observer.latest()
    check_feedback_source(reading, expected)
    check_command_sources(publishers, monotonic_ns() - MAX_AGE_NS, official)
    if command is None or command.handle != official:
        raise RuntimeError("退出前官方发布者已变化")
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
            log.event(
                event="official_command_quiet",
                time_ns=now,
                official_last_received_ns=publishers[command.handle],
            )
            return reading
        if now >= deadline:
            raise RuntimeError("退出后仍在收到官方电机指令")
        wait_until(min(deadline, now + DRIVE_NS // 4))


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


def _publication_matched_count(writer):
    if not hasattr(writer, "_ref"):
        return None
    from ctypes import POINTER, Structure, byref, c_int32, c_uint32
    from cyclonedds.internal import dds_c_t, load_cyclonedds

    class PublicationMatchedStatus(Structure):
        _fields_ = [
            ("total_count", c_uint32),
            ("total_count_change", c_int32),
            ("current_count", c_uint32),
            ("current_count_change", c_int32),
            ("last_subscription_handle", dds_c_t.instance_handle),
        ]

    lib = load_cyclonedds()
    get_status = lib.dds_get_publication_matched_status
    get_status.argtypes = [dds_c_t.entity, POINTER(PublicationMatchedStatus)]
    get_status.restype = c_int32
    status = PublicationMatchedStatus()
    if get_status(writer._ref, byref(status)) < 0:
        return None
    return int(status.current_count)


def wait_writer_matched(writer, *, minimum=2, timeout_s=1.0):
    count = writer.matched_count()
    if count is None:
        return None
    deadline = monotonic_ns() + round(timeout_s * 1e9)
    while count < minimum and monotonic_ns() < deadline:
        sleep(0.002)
        count = writer.matched_count()
        if count is None:
            return None
    if count < minimum:
        raise RuntimeError(f"电机指令发布端未匹配到远端订阅（当前匹配数 {count}，期望 >= {minimum}）")
    return count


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

    def matched_count(self):
        return None if self.writer is None else _publication_matched_count(self.writer)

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
    log.event(event="publisher_closed", time_ns=monotonic_ns(), message=message)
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
