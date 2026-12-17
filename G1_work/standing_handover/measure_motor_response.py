"""对齐底层指令写入和 G1 编码器反馈。只读取已保存的运行记录。"""

import argparse
import json
from pathlib import Path

import numpy as np


def response_interval(times, values, write_ns, direction, threshold):
    """返回可辨认变化跨过指定幅度的采样区间。"""
    if (
        len(times) != len(values)
        or np.any(np.diff(times) <= 0)
        or not np.isfinite(values).all()
        or direction not in (-1, 1)
        or threshold <= 0
    ):
        raise ValueError("反馈序列应按时间排序，且样本、方向和幅度有效")

    start, boundary, end = np.searchsorted(
        times, [write_ns - 200_000_000, write_ns, write_ns + 700_000_000]
    )
    if boundary - start < 5 or end <= boundary or times[end - 1] - write_ns < 675_000_000:
        return {"status": "采样窗口不足"}

    largest_gap_ns = int(np.diff(times[start:end]).max())
    if times[start] - (write_ns - 200_000_000) > 25_000_000 or largest_gap_ns > 25_000_000:
        return {"status": "采样窗口内有较长空档", "largest_gap_ms": largest_gap_ns / 1e6}

    history = values[start:boundary]
    center = float(np.median(history))
    span = float(np.ptp(history))
    result = {"before_median": center, "before_span": span, "threshold": threshold}
    if span >= threshold:
        return {"status": "写入前已出现同量级波动", **result}

    beyond = direction * (values[boundary:end] - center) >= threshold
    edges = np.diff(np.r_[False, beyond, False].astype(np.int8))
    for first, last in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        index = boundary + first
        if times[boundary + last - 1] - times[index] >= 15_000_000:
            return {
                "status": "观测到持续变化",
                "last_below_ns": int(times[index - 1]),
                "first_above_ns": int(times[index]),
                "crossing_interval_after_write_ms": (
                    (times[index - 1:index + 1] - write_ns) / 1e6
                ).tolist(),
                **result,
            }
    return {"status": "未观测到持续变化", **result}


def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def measure(folder, joint, submitted_ns, direction):
    events = records(folder / "events.jsonl")
    first = next((e for e in events if e["event"] == "first_motor_frame"), None)
    if submitted_ns is None:
        write = first
        command = first["command"] if first is not None else None
        previous = next(
            (e["original_command"] for e in events if e["event"] == "release_request"),
            None,
        )
    else:
        writes = [e for e in events if e["event"] == "motor_frame_written"]
        index = next((i for i, e in enumerate(writes) if e["target_submit_ns"] == submitted_ns), None)
        write = writes[index] if index is not None else None
        if write is None or first is None:
            raise ValueError("运行记录里缺少这帧实际写入的时间或目标")
        targets = {f["target_submit_ns"]: f["command"] for f in records(folder / "driven_joints.jsonl")}
        targets[first["time_ns"]] = first["command"]
        command = targets.get(submitted_ns)
        previous = targets.get(writes[index - 1]["target_submit_ns"]) if index else first["command"]
    if write is None or command is None or previous is None or "dds_write_started_ns" not in write:
        raise ValueError("运行记录里缺少这帧实际写入的时间或目标")

    started_ns = write["dds_write_started_ns"]
    with np.load(folder / "drive_feedback.npz", allow_pickle=False) as feedback:
        if np.unique(feedback["publisher"]).size != 1:
            raise ValueError("反馈窗口中存在多个发布者")
        index = feedback["joint_names"].tolist().index(joint)
        times = feedback["state_received_ns"]
        state = feedback["state"][:, index]
        fields = feedback["feedback_fields"].tolist()
        tick = feedback["tick"]
        low, high = np.searchsorted(times, [started_ns - 200_000_000, started_ns + 700_000_000])
        tick_change = np.diff(tick[low:high])
        if np.any(tick_change >= 2**31):
            raise ValueError("测量窗口内的反馈计数倒退")

    result = {
        "joint": joint,
        "target_submit_ns": submitted_ns,
        "dds_write_started_ns": started_ns,
        "dds_write_returned_ns": write["time_ns"],
        "target_position_rad": command[index][0],
        "target_position_change_rad": command[index][0] - previous[index][0],
        "same_tick_pairs": int(np.count_nonzero(tick_change == 0)),
    }
    if np.allclose(command[index], previous[index], rtol=0, atol=1e-5):
        return {**result, "status": "这帧对该关节沿用上一条指令"}

    return {
        **result,
        "write_to_encoder_position": response_interval(
            times, state[:, fields.index("q")], started_ns, direction, np.deg2rad(0.1)
        ),
        "write_to_estimated_torque": response_interval(
            times, state[:, fields.index("tau_est")], started_ns, direction, 0.5
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--joint", required=True)
    parser.add_argument("--target-submit-ns", type=int)
    parser.add_argument("--direction", type=int, choices=(-1, 1), required=True)
    args = parser.parse_args()
    result = measure(args.folder, args.joint, args.target_submit_ns, args.direction)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
