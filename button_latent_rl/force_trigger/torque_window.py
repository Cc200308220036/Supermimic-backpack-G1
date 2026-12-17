"""按接收时间汇总同一控制周期的七轴力矩。"""

from dataclasses import dataclass
import numpy as np


@dataclass
class Interval:
    dt: float | None
    mean: np.ndarray | None
    count: int
    status: str


class TorqueIntervals:
    def __init__(self, period=0.02):
        self.period = period
        self.end = self.tick = self.source = None

    def read(self, end, source, samples):
        start = self.end
        rows = [r for r in samples if (start is None or r[0] > start) and r[0] <= end]
        distinct, status = [], "正常"
        last = start
        max_gap = 0
        for ns, src, tick, *tau in rows:
            if src != source or self.source not in (None, src):
                status = "反馈来源变化"
            if last is not None:
                max_gap = max(max_gap, ns - last)
                if ns <= last:
                    status = "反馈时间异常"
            if self.tick is not None and (tick - self.tick) % (1 << 32) >= (1 << 31):
                status = "设备计数回退"
            if tick != self.tick:
                distinct.append(tau)
            self.tick, self.source, last = tick, src, ns
        dt = None if start is None else (end - start) * 1e-9
        if start is None:
            status = "首次采样"
        elif not rows or last != end or len(distinct) < 3:
            status = "新力矩样本不足"
        elif dt <= 0 or dt > 2 * self.period or max_gap > self.period * 0.5e9:
            status = "反馈间隔过长"
        if any(
            len(r) != 10 or not np.isfinite(np.asarray(r[3:], dtype=float)).all()
            for r in rows
        ):
            status = "力矩数值异常"
        self.end = end
        return Interval(
            dt,
            np.mean(distinct, axis=0) if status == "正常" else None,
            len(distinct),
            status,
        )
