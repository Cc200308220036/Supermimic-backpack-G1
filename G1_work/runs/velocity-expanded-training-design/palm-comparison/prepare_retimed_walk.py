"""沿用 0.15 米/秒参考的做法，逐档回放、拟合摆臂并校准时间。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from prepare_slow_walk import (
    DT,
    OLD,
    Geometry,
    Simulation,
    cfg,
    forward_axis,
    gait,
    measure,
    measure_path,
    poses_of,
    reference,
    write_candidate,
    write_json,
)


GEARS = np.arange(10, 51, 5) / 100
PHASES = (1, 2, 11, 12, 15)
MIRROR = np.array([1, -1, -1, 1, -1, 1, -1])
DEMO_RANGES = ((185, 317), (722, 854))


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def arm_features(geo, poses, sample):
    _, position, velocity = geo.features(poses).T
    lo, hi = np.percentile(position[sample], [5, 95])
    amplitude = (hi - lo) / 2
    speed_scale = np.percentile(abs(velocity[sample]), 90)
    values = np.column_stack(
        ((position - (hi + lo) / 2) / amplitude, velocity / speed_scale)
    )
    return np.clip(values, -1.35, 1.35), amplitude


def fit_arms(geo, names, files):
    samples, angles, amplitudes = [], [], []
    for file, (start, stop) in zip(files, DEMO_RANGES, strict=True):
        manifest = json.loads((file.parent / "manifest.json").read_text())
        if manifest["qpos_names"][7:] != names:
            raise ValueError(f"动捕关节顺序与模型不一致 {file}")
        with np.load(file) as data:
            poses = data["qpos"][start:stop]
        values, amplitude = arm_features(geo, poses, slice(None))
        amplitudes.append(amplitude)
        for side, sign, mirror in ((0, -1, 1), (1, 1, MIRROR)):
            samples.append(np.column_stack((np.ones(len(values)), sign * values)))
            angles.append(poses[:, 7 + geo.arm[side]] * mirror)
    return np.linalg.lstsq(np.concatenate(samples), np.concatenate(angles), rcond=None)[
        0
    ], np.mean(amplitudes)


def rollout(sim, command, *, correct_heading=False):
    with np.load(cfg["inputs"]["standing_pose"]) as stance:
        initial = gait.load_start(sim.model, sim.controller, stance, 0, False)
    fwd = np.r_[
        np.zeros(50),
        command * np.arange(1, 51) / 50,
        np.full(450, command),
        command * (1 - np.arange(1, 51) / 50),
        np.zeros(150),
    ]
    goals = np.column_stack((fwd, np.zeros((len(fwd), 2)))).astype(np.float32)
    trace = sim.run_speed(initial, goals, correct_heading=correct_heading)
    if trace["fell"]:
        raise RuntimeError(f"速度底稿跌倒，指令 {command:.2f} 米/秒")
    poses = trace["qpos"][:, sim.pose_order]
    t = np.arange(len(poses)) * DT
    steady = (t >= PHASES[1]) & (t < PHASES[2])
    return poses, dict(
        seed_path=measure_path(poses, steady),
        seed_foot_slip_m_s=float(trace["slip"][steady[1:]].mean()),
    )


def forward(poses):
    return (np.gradient(poses[:, :2], DT, axis=0) * forward_axis(poses[:, 3:7])).sum(1)


def build_reference(geo, names, seed, gear, coefficients, demo_amplitude):
    start, cruise, brake, stop, end = PHASES
    t = np.arange(len(seed)) * DT
    drive = (t >= cruise) & (t < brake)
    stable = (t >= 2.5) & (t < 10.6)
    features, amplitude = arm_features(geo, seed, stable)
    scale = np.sqrt(amplitude / demo_amplitude)
    poses = seed.copy()
    arms = 7 + geo.arm
    stance = seed[0, arms]
    center = 0.55 * coefficients[0] + 0.45 * (stance[0] + stance[1] * MIRROR) / 2
    weight = smooth((t - start) / 1.2) * smooth((12.55 - t) / 1.45)
    for side, sign, mirror in ((0, -1, 1), (1, 1, MIRROR)):
        walking = (center + scale * ((sign * features) @ coefficients[1:])) * mirror
        poses[:, arms[side]] = stance[side] + weight[:, None] * (walking - stance[side])
    outward = smooth((t - 0.4) / 0.56) * smooth((13.05 - t) / 0.6)
    poses[:, arms[:, 1]] += outward[:, None] * np.deg2rad([4.0, -4.0])

    native = forward(seed)[drive].mean()
    rate = gear / native
    position = PchipInterpolator(t, poses[:, :3])
    joint = PchipInterpolator(t, poses[:, 7:])
    rotation = Slerp(t, Rotation.from_quat(poses[:, 3:7], scalar_first=True))
    for _ in range(3):
        elapsed = np.arange(round(end / (DT * rate)) + 1) * DT
        source_t = np.minimum(elapsed * rate, t[-1])
        result = np.column_stack(
            (
                position(source_t),
                rotation(source_t).as_quat(scalar_first=True),
                joint(source_t),
            )
        )
        steady = (source_t >= cruise) & (source_t < brake)
        actual = forward(result)[steady].mean()
        if abs(actual - gear) < 0.00015:
            break
        rate *= gear / actual
    if abs(actual - gear) >= 0.0004:
        raise ValueError(f"参考速度校准误差 {gear:.3f} / {actual:.3f} 米/秒")

    stop_frame = np.searchsorted(source_t, stop)
    fix = np.clip((elapsed - elapsed[stop_frame] + 0.6) / 0.6, 0, 1)
    result[:, 7 + names.index("right_elbow_joint")] -= (
        np.deg2rad(6) * fix**3 * (10 - 15 * fix + 6 * fix**2)
    )
    ref = reference(result, names)
    return (
        ref,
        source_t,
        dict(
            source_forward_m_s=float(native),
            playback_rate=float(rate),
            swing_scale=float(scale),
        ),
    )


def adjust_shoulder_clearance(sim, geo, row, ref, trace, source_t):
    metrics = row["metrics"]
    if not metrics["completed"]:
        return ref, trace
    minimum = np.minimum(
        metrics["reference_hand_gap_mm"], metrics["tracked_hand_gap_mm"]
    )
    if (minimum > 0).all():
        return ref, trace

    poses = poses_of(ref)
    ref_gaps = geo.inspect(poses, True)[-1]
    track_gaps = geo.inspect(trace["poses"], True)[-1]
    track_t = np.interp(
        np.arange(len(track_gaps)) / 4, np.arange(len(source_t)), source_t
    )
    adjustments = []
    for side, sign in enumerate((1, -1)):
        times = np.r_[
            source_t[ref_gaps[:, side] <= 0], track_t[track_gaps[:, side] <= 0]
        ]
        if len(times):
            start = max(0.4, float(times.min()) - 1.1)
            amount = float(np.clip(3.0 - 0.35 * minimum[side], 3, 7))
            adjustments.append((side, sign * amount, start))

    # 局部调整余量不足时，双臂同步外展，让跟踪模型有时间适应。
    trials = [
        adjustments,
        [(side, amount * 1.5, start) for side, amount, start in adjustments],
    ]
    trials.extend(([(0, 5, 10.4), (1, -7, 10.4)], [(0, 6, 0.4), (1, -8, 0.4)]))
    best_gap = float(minimum.min())
    for trial in trials:
        revised = poses.copy()
        for side, amount, start in trial:
            revised[:, 7 + geo.arm[side, 1]] += np.deg2rad(amount) * smooth(
                (source_t - start) / 0.6
            )
        updated = reference(revised, sim.names)
        replay = sim.track(updated)
        result = measure(geo, updated, replay, source_t, boundaries=PHASES[1:3])
        if not (result["completed"] and result["within_joint_limits"]):
            continue
        gap = min(result["reference_hand_gap_mm"] + result["tracked_hand_gap_mm"])
        if gap > best_gap:
            row["shoulder_clearance_adjustment"] = [
                dict(
                    side=("left", "right")[side],
                    roll_deg=amount,
                    start_source_s=start,
                    ramp_source_s=0.6,
                )
                for side, amount, start in trial
            ]
            row["metrics"] = metrics | result
            ref, trace = updated, replay
            if gap > 0:
                break
            best_gap = gap
    return ref, trace


def make_clip(sim, geo, gear, coefficients, demo_amplitude, *, correct_heading=False):
    seed, seed_metrics = rollout(sim, gear, correct_heading=correct_heading)
    ref, source_t, changes = build_reference(
        geo, sim.names, seed, gear, coefficients, demo_amplitude
    )
    trace = sim.track(ref)
    metrics = (
        measure(geo, ref, trace, source_t, boundaries=PHASES[1:3])
        | changes
        | seed_metrics
    )
    lo, hi = np.flatnonzero((source_t >= PHASES[1]) & (source_t < PHASES[2]))[[0, -1]]
    row = dict(
        clip_id=f"g1_retimed_{round(gear * 100):02d}",
        target_m_s=float(gear),
        seed_command_m_s=float(gear),
        variant="retimed",
        frames=len(source_t),
        duration_s=float((len(source_t) - 1) * DT),
        cruise_frames=[int(lo), int(hi)],
        metrics=metrics,
    )
    ref, trace = adjust_shoulder_clearance(sim, geo, row, ref, trace, source_t)
    return row, ref, trace, source_t


def generate(output, gears, sources):
    torch.set_num_threads(1)
    sim = Simulation(Path(cfg["initialize_from"]))
    geo = Geometry(sim.names)
    coefficients, demo_amplitude = fit_arms(geo, sim.names, sources)
    output.mkdir(parents=True, exist_ok=True)
    report = dict(
        checkpoint=cfg["initialize_from"],
        previous=str(OLD),
        phase_start_source_s=list(PHASES[:-1]),
        arm_recording="CMU 120_19",
        arm_recording_ranges_s=[[63.70, 66.34], [94.44, 97.08]],
        arm_fit=coefficients.tolist(),
        arm_demo_amplitude_m=float(demo_amplitude),
        runs=[],
    )
    for gear in gears:
        row, ref, trace, source_t = make_clip(
            sim, geo, gear, coefficients, demo_amplitude
        )
        write_candidate(output, row, ref, trace, source_t)
        report["runs"].append(row)
        write_json(output / "metrics.json", report)
        print(f"{gear:.2f}", row["metrics"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm-sources", nargs=2, type=Path, required=True)
    parser.add_argument("--gears", nargs="+", type=float, default=GEARS)
    args = parser.parse_args()
    generate(args.output, args.gears, args.arm_sources)
