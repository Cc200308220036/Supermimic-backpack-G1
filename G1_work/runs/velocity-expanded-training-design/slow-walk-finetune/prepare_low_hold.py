"""补入降到 0.10 米/秒后持续前行的参考，并复核物理跟踪。"""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator
from scipy.ndimage import uniform_filter1d

from evaluate import DT, FPS, Geometry, StraightLineFeedback, cfg, gait, schedule
from prepare_slow_walk import (
    forward_axis,
    measure,
    pack_dataset,
    reference,
    write_candidate,
)

TARGET = 0.10
HOLD_SECONDS = 5.0
SEED_LOW_SPEED = 0.115


def candidate(model, controller, feet, network, geo, high):
    goals, phase = schedule(
        [
            (1.0, 0.0, "站立"),
            (2.0, TARGET, "起步"),
            (2.0, TARGET, "低速保持"),
            (3.6, high, "连续升速"),
            (0.8, high, "高速保持"),
            (3.6, TARGET, "连续降速"),
            (HOLD_SECONDS, TARGET, "降速后低速保持"),
            (1.6, 0.0, "减速停车"),
            (2.0, 0.0, "停稳"),
        ]
    )
    hold = np.flatnonzero(phase == "降速后低速保持")
    # 用小幅补偿生成参考，入库速度取回放实测。
    goals[hold, 0] = SEED_LOW_SPEED
    goals[:, 0] = uniform_filter1d(goals[:, 0], 31, mode="nearest")
    records = []
    with np.load(cfg["inputs"]["standing_pose"]) as stance:
        for substeps in (False, True):
            start = gait.load_start(model, controller, stance, 0, False)
            motion = gait.run(
                model,
                controller,
                feet,
                start,
                network,
                goals,
                command_filter=StraightLineFeedback(start, TARGET),
                record_substeps=substeps,
            )
            if motion["fell"]:
                raise ValueError(f"降速后稳走底稿跌倒 {high:.2f}")
            records.append(motion)
    source, replay = records
    np.testing.assert_array_equal(source["qpos"], replay["qpos"])
    indices = np.r_[np.arange(7), controller.qpos]
    poses = source["qpos"][:, indices]
    time = np.arange(len(poses)) * DT
    ref = reference(poses, controller.layout["joint_names"])
    body_velocity = replay["velocity"]
    tracking = dict(
        poses=replay["substep_qpos"][:, indices],
        force=replay["force"],
        slip=replay["slip"],
        velocity=np.column_stack(
            (
                body_velocity[:, 0],
                np.linalg.norm(body_velocity[:, :2], axis=1),
                body_velocity[:, 2],
            )
        ),
        completed=True,
    )
    lo, hi = int(hold[0] + FPS // 2), int(hold[-1] + 1)
    stats = measure(geo, ref, tracking, time, boundaries=(time[lo], time[hi]))
    axis = forward_axis(ref["root_quat_w"][0])
    actual = tracking["poses"][::4, :2]
    stats["tracked_along_line_m_s"] = float(
        ((actual[hi] - actual[lo]) @ axis) / ((hi - lo) * DT)
    )
    valid = (
        stats["within_joint_limits"]
        and abs(stats["reference_m_s"] - TARGET) <= 0.008
        and abs(stats["tracked_along_line_m_s"] - TARGET) <= 0.010
        and min(stats["alternating_landings"]) >= 3
        and stats["foot_slip_m_s"] <= 0.04
        and min(stats["reference_hand_gap_mm"] + stats["tracked_hand_gap_mm"]) > 0
    )
    print(
        f"{high:.2f} 降至 {TARGET:.2f}",
        json.dumps(stats, ensure_ascii=False),
        flush=True,
    )
    if not valid:
        raise ValueError(f"降速后稳走参考需复查 {high:.2f}")
    row = dict(
        clip_id=f"g1_settle_{round(high * 100):02d}_to_10",
        frames=len(time),
        target_m_s=TARGET,
        start_speed_m_s=high,
        duration_s=float(time[-1]),
        variant="post_deceleration_hold",
        cruise_frames=[lo, hi - 1],
        teacher_phases=[dict(phase="持续前行", frames=[lo, hi])],
        metrics=stats,
    )
    return row, ref, tracking, time


def build(original, checkpoint, output):
    manifest = json.loads((original / "selection.json").read_text())
    report = json.loads((original / "metrics.json").read_text())
    model, controller, feet = gait.scene()
    network = ReferenceEvaluator(onnx.load(str(checkpoint / "policy_velocity.onnx")))
    geometry = Geometry(controller.layout["joint_names"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory)
        for name in ("references", "tracking"):
            (stage / name).mkdir()
        for clip in manifest["clips"]:
            key = clip["clip_id"]
            shutil.copyfile(
                original / clip["path"], stage / "references" / f"{key}.npz"
            )
            shutil.copyfile(
                original / "tracking" / f"{key}.npz", stage / "tracking" / f"{key}.npz"
            )
        added = []
        for high in (0.35, 0.50):
            row, ref, tracking, time = candidate(
                model, controller, feet, network, geometry, high
            )
            write_candidate(stage, row, ref, tracking, time)
            added.append(row)
        report["runs"].extend(added)
        report["post_deceleration_hold"] = dict(
            source_dataset=str(original.resolve()),
            seed_checkpoint=str(checkpoint.resolve()),
            clips=[row["clip_id"] for row in added],
            seed_low_speed_m_s=SEED_LOW_SPEED,
        )
        packed = stage / "dataset"
        pack_dataset(stage, packed, report, report["runs"])
        packed.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"输出已存在 {args.output}")
    torch.set_num_threads(1)
    build(args.original, args.checkpoint, args.output)
