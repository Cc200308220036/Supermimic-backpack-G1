"""右臂七轴原始反馈、控制周期均值及机上只读采集。"""

import json
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic, sleep

import numpy as np

from .observe_robot import ARM_TORQUE_AXES, ARM_TORQUE_SAMPLE, NAMES, Observer


def open_log(folder):
    stream = (folder / "arm_force.jsonl").open("x")
    header = {
        "type": "columns",
        "samples": [
            "received_ns",
            "source",
            "device_tick",
            *[NAMES[i] for i in ARM_TORQUE_AXES],
        ],
        "torque_unit": "N m",
        "force_unit": "N",
        "force_axis": "anchor +X, positive resistance",
    }
    stream.write(json.dumps(header) + "\n")
    stream.flush()
    return stream


class TorqueIntervals:
    def __init__(self, period):
        self.period = period
        self.previous_ns = None
        self.previous_tick = None
        self.previous_source = None

    def read(self, reading, packet):
        end = reading.received_ns
        start = self.previous_ns
        rows = [
            row
            for row in ARM_TORQUE_SAMPLE.iter_unpack(packet)
            if (start is None or start < row[0]) and row[0] <= end
        ]
        distinct = []
        reason = None
        last_ns = start
        max_gap = 0
        for ns, source, tick, *tau in rows:
            if source != reading.handle or (
                self.previous_source is not None and self.previous_source != source
            ):
                reason = "反馈来源变化"
            if last_ns is not None:
                max_gap = max(max_gap, ns - last_ns)
                if ns <= last_ns:
                    reason = "反馈时间异常"
            last_ns = ns
            if (
                self.previous_tick is not None
                and self.previous_tick != tick
                and (tick - self.previous_tick) % (1 << 32) >= (1 << 31)
            ):
                reason = "设备计数回退"
            if tick != self.previous_tick:
                distinct.append(tau)
            self.previous_tick = tick
            self.previous_source = source
        if start is None:
            reason = "首次采样"
        elif not rows or rows[-1][0] != end or len(distinct) < 3:
            reason = "新力矩样本不足"
        elif end - start > 2 * self.period * 1e9 or max_gap > self.period * 1e9 / 2:
            reason = "反馈间隔过长"
        if rows and not np.isfinite([r[3:] for r in rows]).all():
            reason = "力矩数值异常"
            rows = [
                (*row[:3], *(v if np.isfinite(v) else None for v in row[3:]))
                for row in rows
            ]
        mean = np.mean(distinct, axis=0) if distinct and reason is None else None
        self.previous_ns = end
        return {
            "received_ns": end,
            "interval_s": None if start is None else (end - start) * 1e-9,
            "samples": rows,
            "unique_ticks": len(distinct),
            "max_gap_ms": max_gap * 1e-6,
            "sample_status": reason or "正常",
            "mean_tau_nm": None if mean is None else mean.tolist(),
        }


def capture_only(interface, seconds, runs):
    folder = Path(mkdtemp(prefix="arm-torque-", dir=runs))
    print(f"本次只读采样 {folder}", flush=True)
    period = 0.02
    batches = TorqueIntervals(period)
    count = 0
    observer = Observer(interface, receive_command=False, arm_torque=True)
    try:
        deadline = monotonic() + seconds
        with open_log(folder) as stream:
            while monotonic() < deadline:
                sleep(min(period, max(0.0, deadline - monotonic())))
                reading, packet = observer.state_with_arm_samples()
                if reading is None or reading.received_ns == batches.previous_ns:
                    continue
                row = batches.read(reading, packet)
                count += len(row["samples"])
                stream.write(
                    json.dumps(
                        {"phase": "只读采样", **row},
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
                stream.flush()
    finally:
        observer.state_channel.Close()
    if not count:
        raise RuntimeError("采样期间未收到电机反馈")
    print(f"已记录 {count} 条七轴力矩，文件 {folder / 'arm_force.jsonl'}", flush=True)
    return 0
