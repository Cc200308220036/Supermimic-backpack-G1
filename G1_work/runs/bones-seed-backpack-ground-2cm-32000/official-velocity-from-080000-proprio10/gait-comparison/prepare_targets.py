"""从既有速度采样窗口中标记自然、持续直行的帧，按原片排除配对评测动作。"""

import json
from pathlib import Path
import re

import numpy as np


def main():
    output = Path(__file__).resolve().parent
    experiment = output.parent
    packed = experiment.parent / "official-velocity-distillation/packed"
    held_out = set(
        json.loads(
            (experiment / "evaluation/gait-065000-straight-20261202.json").read_text()
        )["reference_by_file"]["0.75"]
    )
    names = json.loads((packed / "motion_names.json").read_text())
    ends, quat, velocity, turn = (
        np.load(packed / (key + ".npy"), mmap_mode="r")
        for key in ("motion_ends", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w")
    )
    intervals = {}
    sources = set()
    for line in (experiment / "velocity-reference.jsonl").read_text().splitlines():
        row = json.loads(line)
        i = row["index"]
        source = names[i].rsplit("@", 1)[0]
        original = re.sub(r"_M(?=\.csv$)", "", source)
        if original in held_out or not re.fullmatch(
            r"walk_forward_(normal|relax|loop)_\d+__A\d+", Path(original).stem
        ):
            continue
        base = int(ends[i - 1]) if i else 0
        lo, hi = row["start"], row["end"]
        if hi - lo < 51:
            continue
        s = slice(base + lo, base + hi)
        w, x, y, z = quat[s].T
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        c, sn = np.cos(yaw), np.sin(yaw)
        vx, vy = velocity[s, :2].T
        twist = np.stack((c * vx + sn * vy, -sn * vx + c * vy, turn[s, 2]), axis=1)
        smooth = np.stack(
            [np.convolve(x, np.ones(25) / 25, mode="valid") for x in twist.T], axis=1
        )
        straight = (
            (smooth[:, 0] >= 0.55)
            & (smooth[:, 0] <= 1.4)
            & (np.abs(smooth[:, 1]) <= 0.15)
            & (np.abs(smooth[:, 2]) <= 0.35)
        )
        stable = np.ptp(
            np.lib.stride_tricks.sliding_window_view(smooth[:, 0], 27), axis=-1
        )
        valid = (
            np.convolve(straight.astype(int), np.ones(27, dtype=int), mode="valid")
            == 27
        ) & (stable <= 0.25)
        changes = (
            np.flatnonzero(np.diff(np.r_[False, valid, False].astype(int))) + lo + 25
        )
        if changes.size:
            intervals.setdefault(names[i], []).extend(changes.reshape(-1, 2).tolist())
            sources.add(original)
    if not intervals:
        raise ValueError("没有符合条件的直行参考帧")
    count = sum(b - a for ranges in intervals.values() for a, b in ranges)
    result = {
        "excluded_sources": sorted(held_out),
        "source_count": len(sources),
        "eligible_frames": count,
        "intervals": intervals,
    }
    (output / "gait-targets.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        "自然直行原片",
        len(sources),
        "存储窗口",
        len(intervals),
        "合格帧",
        count,
        "排除原片及其镜像",
        len(held_out),
    )


if __name__ == "__main__":
    main()
