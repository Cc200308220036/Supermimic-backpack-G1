"""从物理回放提取减速到零及双脚停稳参考。"""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator

from evaluate import (
    DT,
    FPS,
    ROUTES,
    Geometry,
    StraightLineFeedback,
    cfg,
    gait,
    schedule,
)
from prepare_slow_walk import pack_dataset, reference, write_candidate


def candidate(model, controller, feet, network, geo, route, extra_hold):
    if route == "direct":
        segments = ROUTES["fast"][:3] + ROUTES["fast"][-2:]
    else:
        segments = ROUTES["fast"]
    goals, phase = schedule(
        [
            (
                duration + (extra_hold if i == len(segments) - 3 else 0),
                0.10 if speed == 0.15 else speed,
                name,
            )
            for i, (duration, speed, name) in enumerate(segments)
        ]
    )
    with np.load(cfg["inputs"]["standing_pose"]) as stance:
        start = gait.load_start(model, controller, stance, 0, False)
    raw = gait.run(
        model,
        controller,
        feet,
        start,
        network,
        goals,
        command_filter=StraightLineFeedback(start, 0.10),
        record_substeps=True,
    )
    if raw["fell"]:
        return None
    brake = int(np.flatnonzero(phase == "减速停车")[0])
    hold = int(np.flatnonzero(phase == "停稳")[0])
    begin = brake - FPS
    support = raw["force"] > 10
    twists = raw["velocity"]
    planar = np.linalg.norm(twists[:, :2], axis=1)
    quiet = (planar < 0.05) & (abs(twists[:, 2]) < 0.10) & support.all(1)
    if not quiet[-FPS:].all():
        return None
    landing = np.argwhere(~support[:-2] & support[1:-1] & support[2:])
    landing = landing[landing[:, 0] >= brake]
    if not len(landing):
        return None
    last_foot = ("left", "right")[landing[-1, 1]]
    order = np.r_[np.arange(7), controller.qpos]
    physical = raw["substep_qpos"][4 * begin :, order]
    expected = raw["qpos"][begin:, order]
    np.testing.assert_array_equal(expected, physical[::4])
    *_, gaps = geo.inspect(physical, True)
    if gaps.min() <= 0:
        return None
    ref = reference(expected, controller.layout["joint_names"])
    time = np.arange(len(expected)) * DT
    trace = dict(
        poses=physical,
        force=raw["force"][begin:],
        slip=raw["slip"][begin:],
        velocity=np.column_stack(
            (twists[begin:, 0], planar[begin:], twists[begin:, 2])
        ),
        completed=True,
    )
    stats = dict(
        final_support_s=float(np.count_nonzero(quiet[hold:]) / FPS),
        final_second_peak_speed_m_s=float(planar[-FPS:].max()),
        tracked_hand_gap_mm=(1000 * gaps.min(0)).tolist(),
        last_landing_foot=last_foot,
        added_high_hold_s=extra_hold,
    )
    row = dict(
        clip_id=f"g1_park_{route}_{last_foot}",
        frames=len(expected),
        target_m_s=0.50,
        duration_s=float(time[-1]),
        variant="parking",
        cruise_frames=[0, brake - begin - 1],
        teacher_phases=[
            dict(phase="停车制动", frames=[brake - begin, hold - begin]),
            dict(phase="原地停稳", frames=[hold - begin, len(expected)]),
        ],
        metrics=stats,
    )
    return row, ref, trace, time


def build(original, checkpoint, output):
    manifest = json.loads((original / "selection.json").read_text())
    report = json.loads((original / "metrics.json").read_text())
    model, controller, feet = gait.scene()
    network = ReferenceEvaluator(onnx.load(str(checkpoint / "policy_velocity.onnx")))
    geo = Geometry(controller.layout["joint_names"])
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
        by_route = {}
        for route in ("direct", "transition"):
            choices = {}
            for offset in (0, 0.22, 0.44, 0.66, 0.88, 1.10):
                result = candidate(model, controller, feet, network, geo, route, offset)
                if result is not None:
                    choices.setdefault(
                        result[0]["metrics"]["last_landing_foot"], result
                    )
                if len(choices) == 2:
                    break
            if not choices:
                raise ValueError(f"停车路线没有满足实测条件的参考 {route}")
            by_route[route] = choices
        if set().union(*(set(choices) for choices in by_route.values())) != {
            "left",
            "right",
        }:
            raise ValueError("停车参考需覆盖两侧落脚")
        added = []
        for choices in by_route.values():
            for row, ref, trace, time in choices.values():
                write_candidate(stage, row, ref, trace, time)
                print(row["clip_id"], row["metrics"], flush=True)
                added.append(row)
        report["runs"].extend(added)
        report["parking"] = dict(
            source_dataset=str(original.resolve()),
            source_checkpoint=str(checkpoint.resolve()),
            clips=[row["clip_id"] for row in added],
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
