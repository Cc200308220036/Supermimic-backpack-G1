"""单独接收底层反馈，控制线程只读取最新的本地快照。"""

from multiprocessing import get_context
import os
import pickle
import resource
from threading import Lock
from time import monotonic_ns, sleep
from types import SimpleNamespace

from .observe_robot import NAMES, STATE_FIELDS, Observer, Reading, state_values


FEEDBACK_PRIORITY = 32


def prioritize_feedback_threads():
    limit, _ = resource.getrlimit(resource.RLIMIT_RTPRIO)
    if limit != resource.RLIM_INFINITY and limit < FEEDBACK_PRIORITY:
        return 0
    for entry in os.listdir("/proc/self/task"):
        tid = int(entry)
        try:
            os.sched_setscheduler(tid, os.SCHED_FIFO, os.sched_param(FEEDBACK_PRIORITY))
        except ProcessLookupError:
            continue
    return os.sched_getparam(0).sched_priority


def pack_state(reading):
    if reading is None:
        return None
    message = reading.message
    return (
        reading.received_ns,
        reading.handle,
        message.mode_machine,
        message.mode_pr,
        message.tick,
        tuple(message.imu_state.quaternion),
        tuple(message.imu_state.gyroscope),
        state_values(message),
        tuple(motor.mode for motor in message.motor_state[len(NAMES) :]),
    )


def unpack_state(snapshot):
    if snapshot is None:
        return None
    received_ns, handle, mode_machine, mode_pr, tick, quat, gyro, motors, extra_modes = snapshot
    motors.setflags(write=False)
    motor_state = [SimpleNamespace(**dict(zip(STATE_FIELDS, row))) for row in motors]
    motor_state.extend(SimpleNamespace(mode=mode) for mode in extra_modes)
    message = SimpleNamespace(
        mode_machine=mode_machine,
        mode_pr=mode_pr,
        tick=tick,
        imu_state=SimpleNamespace(quaternion=quat, gyroscope=gyro),
        motor_state=motor_state,
        decoded_state_values=motors,
    )
    return Reading(received_ns, handle, message)


def receive_feedback(interface, packet, length, generation, gap_reset, lock, stopped, *, cpu_affinity=None):
    if cpu_affinity is not None:
        # 在创建接收端前绑核，让数据分发线程继承反馈进程的核范围。
        os.sched_setaffinity(0, cpu_affinity)
        if os.sched_getaffinity(0) != cpu_affinity:
            raise RuntimeError(f"独立反馈进程未获得所需的 CPU {sorted(cpu_affinity)}")
    prioritize_feedback_threads()
    observer = Observer(interface, receive_command=False)
    priority = prioritize_feedback_threads()
    size = len(packet)
    view = memoryview(packet).cast("B")
    old_state = state_packet = None
    checked_after_first_state = False
    reset = gap_reset.value
    while not stopped.is_set():
        if reset != gap_reset.value:
            reset = gap_reset.value
            observer.reset_gap_measurement()
        state, buttons, stop_ns, stick = observer.feedback()
        if state is not old_state:
            state_packet = pack_state(state)
            old_state = state
        if state is not None and not checked_after_first_state:
            priority = prioritize_feedback_threads()
            checked_after_first_state = True
        gap_max, gaps = observer.gap_measurement()
        recent = monotonic_ns() - 15_000_000_000
        payload = pickle.dumps(
            (
                state_packet,
                buttons,
                stop_ns,
                stick,
                priority,
                gap_max,
                [gap for gap in gaps if gap[0] >= recent],
            ),
            protocol=5,
        )
        if len(payload) > size:
            raise RuntimeError("底层反馈快照超过容量")
        with lock:
            view[: len(payload)] = payload
            length.value = len(payload)
            generation.value += 1
        stopped.wait(0.002)


class ProcessObserver:
    def __init__(self, interface, *, cpu_affinity=None):
        if cpu_affinity is not None:
            missing = cpu_affinity - os.sched_getaffinity(0)
            if missing:
                raise RuntimeError(f"独立反馈进程需要可用的 CPU {sorted(missing)}")
        context = get_context("spawn")
        self.packet = context.RawArray("B", 65_536)
        self.length = context.RawValue("i", 0)
        self.generation = context.RawValue("Q", 0)
        self.gap_reset = context.RawValue("Q", 0)
        self.packet_lock = context.Lock()
        self.stopped = context.Event()
        self.reader = context.Process(
            target=receive_feedback,
            name="standing-feedback",
            args=(
                interface,
                self.packet,
                self.length,
                self.generation,
                self.gap_reset,
                self.packet_lock,
                self.stopped,
            ),
            kwargs={"cpu_affinity": cpu_affinity},
        )
        self.cache_lock = Lock()
        self.cached_generation = 0
        self.cached = (None, None, 0, None, 0, 0, [])
        self.interface = interface
        self.command_cpu = 5 if cpu_affinity is not None else None

    def __enter__(self):
        self.reader.start()
        try:
            # 指令来源在发布指令的进程中核对，发布者标识与本机写入端来自同一个 DDS 实例。
            cpus = os.sched_getaffinity(0)
            try:
                if self.command_cpu is not None:
                    os.sched_setaffinity(0, {self.command_cpu})
                self.commands = Observer(self.interface, receive_state=False)
            finally:
                os.sched_setaffinity(0, cpus)
            deadline = monotonic_ns() + 2_000_000_000
            while self.latest()[0] is None:
                if not self.reader.is_alive() or monotonic_ns() >= deadline:
                    raise RuntimeError("独立反馈进程未收到电机反馈")
                sleep(0.01)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stopped.set()
        self.reader.join(timeout=0.5)
        if self.reader.is_alive():
            self.reader.terminate()
            self.reader.join()

    def snapshot(self):
        if not self.reader.is_alive():
            raise RuntimeError("反馈进程已退出")
        with self.cache_lock:
            if not self.packet_lock.acquire(False):
                return self.cached
            try:
                if self.cached_generation == self.generation.value:
                    return self.cached
                generation = self.generation.value
                payload = bytes(memoryview(self.packet).cast("B")[: self.length.value])
            finally:
                self.packet_lock.release()
            raw_state, buttons, stop_ns, stick, priority, gap_max, gaps = pickle.loads(payload)
            state = self.cached[0]
            if raw_state is None or state is None or raw_state[0] != state.received_ns:
                state = unpack_state(raw_state)
            self.cached = state, buttons, stop_ns, stick, priority, gap_max, gaps
            self.cached_generation = generation
            return self.cached

    def latest(self):
        state = self.snapshot()[0]
        _, command, writers = self.commands.latest()
        return state, command, writers

    def remote(self):
        state, buttons, stop_ns, stick, *_ = self.snapshot()
        return 0 if state is None else state.received_ns, buttons, stop_ns, stick

    def feedback_priority(self):
        return self.snapshot()[4]

    def gaps_since(self, since_ns):
        return [(time_ns, gap) for time_ns, gap in self.snapshot()[-1] if time_ns >= since_ns]

    def reset_gap_measurement(self):
        self.gap_reset.value += 1

    def gap_measurement(self):
        return self.snapshot()[-2:]
