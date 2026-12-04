"""保留原参考，补入速度分支回放生成的连续升降速教师。"""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch
from supermimic.tasks.navigation_commands import (
    TRANSITION_DOWN,
    TRANSITION_HIGH,
    TRANSITION_LOW,
    TRANSITION_PERIOD,
    TRANSITION_UP,
    transition_speed,
)

from prepare_retimed_walk import (
    MIRROR,
    PHASES,
    arm_features,
    forward,
    make_clip,
    smooth,
)
from prepare_slow_walk import (
    DT,
    FPS,
    Geometry,
    Simulation,
    cfg,
    gait,
    measure,
    measure_path,
    pack_dataset,
    reference,
    write_candidate,
)


def phase(label, start, end):
    return {"phase": label, "frames": [int(start), int(end)]}


def transition(sim, geo, high, coefficient, amplitude, *, correct_heading=False):
    m, c = sim.model, sim.controller
    with np.load(cfg["inputs"]["standing_pose"]) as stance:
        initial = gait.load_start(m, c, stance, 0, False)
    before = 4 * FPS
    age = torch.arange(1, TRANSITION_PERIOD + 1)
    speed = np.r_[
        np.zeros(FPS),
        np.linspace(0, 0.10, FPS + 1)[1:],
        np.full(2 * FPS, 0.10),
        transition_speed(age, high).numpy(),
        np.linspace(0.10, 0, 61)[1:],
        np.zeros(2 * FPS),
    ]
    command = np.column_stack((speed, np.zeros((len(speed), 2)))).astype(np.float32)
    raw = sim.run_speed(initial, command, correct_heading=correct_heading)
    if raw["fell"]:
        raise ValueError(f"连续变速底稿跌倒 {high:.2f}")
    poses = raw["qpos"][:, sim.pose_order]
    t = np.arange(len(poses)) * DT
    steady = slice(before, before + TRANSITION_PERIOD)
    features, swing = arm_features(geo, poses, steady)
    arms = 7 + geo.arm
    stance = poses[0, arms].copy()
    center = 0.55 * coefficient[0] + 0.45 * (stance[0] + stance[1] * MIRROR) / 2
    stop = (before + TRANSITION_PERIOD + 60) * DT
    weight = smooth((t - 1) / 1.2) * smooth((stop + 0.55 - t) / 1.45)
    for side, sign, mirror in ((0, -1, 1), (1, 1, MIRROR)):
        arm = (
            center + np.sqrt(swing / amplitude) * ((sign * features) @ coefficient[1:])
        ) * mirror
        poses[:, arms[side]] = stance[side] + weight[:, None] * (arm - stance[side])
    outward = smooth((t - 0.4) / 0.6)
    poses[:, arms[:, 1]] += outward[:, None] * np.deg2rad([7, -8])
    poses[:, 7 + sim.names.index("right_elbow_joint")] -= np.deg2rad(6) * smooth(
        (t - stop + 0.6) / 0.6
    )
    ref = reference(poses, sim.names)
    trace = sim.track(ref)
    planned = [
        phase("升速", before + TRANSITION_UP, before + TRANSITION_HIGH),
        phase("减速", before + TRANSITION_DOWN, before + TRANSITION_LOW),
    ]
    bounds = np.asarray([p["frames"] for p in planned])
    velocity = forward(poses)
    start, end = bounds[0, 0], bounds[-1, 1]
    moving = (np.arange(len(t)) >= start) & (np.arange(len(t)) < end)
    metrics = measure(geo, ref, trace, t, boundaries=(t[start], t[end])) | dict(
        seed_path=measure_path(poses, moving),
        seed_foot_slip_m_s=float(raw["slip"][moving[1:]].mean()),
        reference_ramp_speed_mean_m_s=[float(velocity[a:b].mean()) for a, b in bounds],
        reference_ramp_endpoint_m_s=[
            np.round(
                [velocity[a - 12 : a + 13].mean(), velocity[b - 12 : b + 13].mean()], 4
            ).tolist()
            for a, b in bounds
        ],
    )
    if not trace["completed"] or min(metrics["reference_hand_gap_mm"]) < 0:
        raise ValueError(f"连续变速教师未通过回放或手部间距检查 {high:.2f} {metrics}")
    row = dict(
        clip_id=f"g1_transition_10_{round(high * 100):02d}",
        frames=len(t),
        target_m_s=high,
        duration_s=float(t[-1]),
        variant="transition",
        cruise_frames=[before + TRANSITION_HIGH, before + TRANSITION_DOWN - 1],
        teacher_phases=planned,
        metrics=metrics,
    )
    return row, ref, trace, t


def main(original, output, *, correct_heading=False):
    manifest = json.loads((original / "selection.json").read_text())
    report = json.loads((original / "metrics.json").read_text())
    clips = [clip for clip in manifest["clips"] if clip["variant"] != "transition"]
    clip_ids = {clip["clip_id"] for clip in clips}
    rows = {row["clip_id"]: row for row in report["runs"] if row["clip_id"] in clip_ids}
    coefficients = np.asarray(report["arm_fit"])
    amplitude = report["arm_demo_amplitude_m"]
    if correct_heading:
        report.update(heading_feedback=True, source_dataset=str(original.resolve()))
    torch.set_num_threads(1)
    sim = Simulation(Path(cfg["initialize_from"]))
    geo = Geometry(sim.names)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        for name in ("references", "tracking"):
            (stage / name).mkdir()
        for clip in clips:
            key = clip["clip_id"]
            path = original / clip["path"]
            if correct_heading:
                rows[key], ref, trace, source_t = make_clip(
                    sim,
                    geo,
                    clip["target_forward_m_s"],
                    coefficients,
                    amplitude,
                    correct_heading=True,
                )
                write_candidate(stage, rows[key], ref, trace, source_t)
                print(key, rows[key]["metrics"], flush=True)
            else:
                with np.load(path) as motion:
                    source_t = motion["source_time_s"]
                shutil.copyfile(path, stage / "references" / f"{key}.npz")
                shutil.copyfile(
                    original / "tracking" / f"{key}.npz",
                    stage / "tracking" / f"{key}.npz",
                )
            start, cruise, brake, stop = np.searchsorted(source_t, PHASES[:-1])
            rows[key]["teacher_phases"] = [
                phase("起步加速", start, cruise),
                phase("持续前行", cruise, brake),
                phase("减速", brake, stop),
            ]
        report["runs"] = list(rows.values())
        for high in (0.35, 0.45, 0.50):
            row, ref, trace, t = transition(
                sim,
                geo,
                high,
                coefficients,
                amplitude,
                correct_heading=correct_heading,
            )
            write_candidate(stage, row, ref, trace, t)
            report["runs"].append(row)
            print(row["clip_id"], row["metrics"], flush=True)
        packed = stage / "dataset"
        pack_dataset(stage, packed, report, report["runs"])
        packed.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--correct-heading",
        action="store_true",
        help="重跑九档和连续变速底稿，跟随各自起步直线",
    )
    args = parser.parse_args()
    main(args.original, args.output, correct_heading=args.correct_heading)
