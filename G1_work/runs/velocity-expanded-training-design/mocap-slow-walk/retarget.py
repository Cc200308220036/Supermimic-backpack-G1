"""缩短原始步行动捕的步幅并校正落脚，再以背包 G1 的动作分支跟踪。"""

import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.ndimage import binary_closing, gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "palm-comparison"))

from prepare_slow_walk import (  # noqa: E402
    DT,
    Geometry,
    Simulation,
    cfg,
    correlation,
    forward_axis,
    heading,
    poses_of,
    ramp,
    reference,
    write_candidate,
    write_json,
)

GEARS = np.arange(10, 51, 5) / 100


def blocks(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def align(poses):
    """以原行走的平均骨盆朝向作为世界前向，消除长段的线性航向偏移。"""
    yaw = np.unwrap(heading(poses[:, 3:7]))
    t = np.arange(len(poses)) * DT
    slope, center = np.polyfit(t, yaw, 1)
    basis = Rotation.from_euler("z", -center)
    orientation = Rotation.from_quat(poses[:, 3:7], scalar_first=True)
    align_yaw = Rotation.from_euler("z", (-center - slope * t)[:, None])
    poses[:, 3:7] = (align_yaw * orientation).as_quat(scalar_first=True)
    xy = poses[:, :2] - poses[0, :2]
    poses[:, :2] = basis.apply(np.c_[xy, np.zeros(len(xy))])[:, :2]
    return align_yaw


def plantar_geometry(geo, poses):
    feet, _, soles, _, _ = geo.inspect(poses)
    rotations = []
    for q in poses:
        geo.place(q)
        rotations.append(geo.data.xquat[geo.feet].copy())
    return feet, soles, np.asarray(rotations)


def estimate_support(feet, soles, speed):
    planar = gaussian_filter1d(feet[..., :2], 1.7, axis=0, mode="nearest")
    velocity = np.linalg.norm(np.gradient(planar, DT, axis=0), axis=-1)
    height = soles - np.percentile(soles, 20, axis=0)
    support = (height < 0.018) & (velocity < min(0.19, 0.6 * speed + 0.035))
    return binary_closing(support, structure=np.ones((3, 1)), border_value=1)


def pin_stance(foot_pos, support, delta_to_sole):
    """把接近静止的支撑中段固定在一个足底点，两端平滑衔接。"""
    points = foot_pos[:, :2] + delta_to_sole
    offset = np.zeros_like(points)
    count = 0
    i = np.arange(len(foot_pos))
    for lo, hi in blocks(support):
        if hi - lo < 5:
            continue
        anchor = np.median(points[lo:hi], axis=0)
        weight = ramp((i - lo + 5) / 5) * ramp((hi + 4 - i) / 5)
        offset += weight[:, None] * (anchor - points)
        count += 1
    foot_pos[:, :2] += offset
    return count


def local_sole_height(geo, orientations):
    m = geo.model
    depths = []
    for s, group in enumerate(geo.soles):
        foot = orientations[s]
        capsule = Rotation.from_quat(m.geom_quat[group], scalar_first=True)
        axis = capsule.apply([0.0, 0.0, 1.0])
        z_axis = foot.as_matrix()[:, 2, :]
        z = z_axis @ m.geom_pos[group].T
        depth = z - m.geom_size[group, 0] - abs(z_axis @ axis.T) * m.geom_size[group, 1]
        depths.append(depth.min(1))
    return np.column_stack(depths)


def fit_support_legs(geo, sample, poses, ankles, ankle_quat, floor):
    """同时求骨盆高度和腿部关节，保留落脚点与原片的支撑膝伸展。"""
    model, data = geo.model, geo.data
    indices = np.r_[2, 7 + geo.leg.ravel()]
    dofs = np.r_[2, geo.leg_dofs.ravel()]
    knees = np.array([4, 10])
    lower = np.r_[0.69, geo.limits[geo.leg.ravel(), 0]]
    upper = np.r_[0.84, geo.limits[geo.leg.ravel(), 1]]
    lower[knees] = np.deg2rad(5)
    seeds = poses[:, indices].copy()
    preferred = sample[:, indices].copy()
    preferred[:, knees] = np.maximum(preferred[:, knees], np.deg2rad(9))
    support = np.exp(-(floor - floor.min(1, keepdims=True)) / 0.016)
    knee_weight = 0.020 * np.sqrt(support)
    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros_like(jac_pos)
    solution = None
    ankle_error = 0.0
    for i, pose in enumerate(poses):
        reference_quat = ankle_quat[i]
        reference_rot = Rotation.from_quat(
            reference_quat, scalar_first=True
        ).as_matrix()
        seed = seeds[i] if solution is None else solution + seeds[i] - seeds[i - 1]
        seed = np.clip(seed, lower, upper)
        jacobian = np.zeros((15, len(indices)))
        previous = None

        def evaluate(values):
            nonlocal previous, errors
            if previous is not None and np.array_equal(previous, values):
                return
            previous = values.copy()
            errors = np.empty(15)
            pose[indices] = values
            geo.place(pose)
            for side, body in enumerate(geo.feet):
                start = side * 6
                errors[start : start + 3] = data.xpos[body] - ankles[i, side]
                angle = np.zeros(3)
                mujoco.mju_subQuat(angle, data.xquat[body], reference_quat[side])
                errors[start + 3 : start + 6] = 0.15 * (reference_rot[side] @ angle)
                mujoco.mj_jacBody(model, data, jac_pos, jac_rot, body)
                jacobian[start : start + 3] = jac_pos[:, dofs]
                jacobian[start + 3 : start + 6] = 0.15 * jac_rot[:, dofs]
            errors[12:14] = knee_weight[i] * (values[knees] - preferred[i, knees])
            jacobian[[12, 13], knees] = knee_weight[i]
            errors[14] = 0.018 * (values[0] - seed[0])
            jacobian[14, 0] = 0.018

        def residual(values):
            evaluate(values)
            return errors.copy()

        def jac(values):
            evaluate(values)
            return jacobian.copy()

        errors = None
        solution = least_squares(
            residual,
            seed,
            jac=jac,
            bounds=(lower, upper),
            ftol=1e-7,
            gtol=1e-8,
            max_nfev=24,
        ).x
        pose[indices] = solution
        geo.place(pose)
        ankle_error = max(
            ankle_error,
            float(np.linalg.norm(data.xpos[geo.feet] - ankles[i], axis=-1).max()),
        )
    return ankle_error


def shape(
    raw,
    gear,
    geo,
    wider_arm=0,
    *,
    flattening=1.0,
    tempo_exponent=0.34,
    preserve_extension=False,
):
    t = np.arange(len(raw)) * DT
    original_speed = float(
        np.sum(
            np.gradient(raw[:, :2], DT, axis=0) * forward_axis(raw[:, 3:7]), axis=1
        ).mean()
    )
    speed_ratio = min(1.0, gear / original_speed)
    rate = speed_ratio**tempo_exponent
    dest_t = np.arange(int(t[-1] / (DT * rate)) + 1) * DT
    src_t = np.minimum(t[-1], dest_t * rate)
    sample = CubicSpline(t, raw)(src_t)
    raw_root = Slerp(t, Rotation.from_quat(raw[:, 3:7], scalar_first=True))(src_t)
    sample[:, 3:7] = raw_root.as_quat(scalar_first=True)
    foot, floor, rot = plantar_geometry(geo, sample)
    raw_support = estimate_support(foot, floor, rate * original_speed)

    pose = sample.copy()
    align_yaw = align(pose)
    # 踝位绕各帧骨盆旋转，保持相对骨盆的原始左右步相。
    target = pose[:, None, :3] + np.stack(
        [align_yaw.apply(foot[:, s] - sample[:, :3]) for s in range(2)], axis=1
    )
    trend = np.linspace(0, pose[-1, 1] - pose[0, 1], len(pose))
    pose[:, 1] -= trend
    target[..., 1] -= trend[:, None]
    oriented = forward_axis(pose[:, 3:7])
    vx = np.gradient(pose[:, :2], DT, axis=0) * oriented
    stride = float((gear - vx[:, 1].mean()) / vx[:, 0].mean())
    pose[:, 0] *= stride
    target[..., 0] *= stride
    rotated_feet = []
    for s in range(2):
        angles = (
            align_yaw * Rotation.from_quat(rot[:, s], scalar_first=True)
        ).as_euler("xyz")
        flatten = 1 - flattening * (1 - np.clip(np.sqrt(stride), 0.45, 1.0))
        angles[:, :2] *= flatten
        rotated_feet.append(Rotation.from_euler("xyz", angles))
    ankle_quat = np.stack([f.as_quat(scalar_first=True) for f in rotated_feet], axis=1)
    contact_offset = [f.apply([0.031, 0.0, -0.034])[:, :2] for f in rotated_feet]
    for offset in contact_offset:
        offset[:, 0] *= stride

    # 比较两脚各自的接地高度，保留相位并按低速步态缩小过高的摆动。
    floor_center = np.percentile(floor, 15, axis=0)
    normalized = floor - floor_center
    swing_p93 = np.percentile(normalized, 93, axis=0)
    wanted = 0.023 + 0.052 * gear
    vertical_scale = np.clip(wanted / np.maximum(0.012, swing_p93), 0.42, 1.65)
    new_floor = -0.003 + gaussian_filter1d(
        np.maximum(normalized, 0) * vertical_scale, 1.0, axis=0, mode="nearest"
    )
    new_floor -= np.maximum(new_floor.min(1) - 0.005, 0)[:, None]
    target[..., 2] = new_floor - local_sole_height(geo, rotated_feet)
    # 整体地面偏差先从骨盆消除，脚部的局部变化交给逆运动学。
    pose[:, 2] -= (
        float(np.median(floor_center)) + 0.003 + 0.008 * max(0.0, 1.0 - stride)
    )
    anchors = [
        pin_stance(target[:, s], raw_support[:, s], contact_offset[s]) for s in range(2)
    ]
    before_z = pose[:, 2].copy()

    # 原始幅度偏大的摆臂随步幅缩小。保持原录制的相位及肩肘腕关系。
    arm = 7 + geo.arm
    arm_center = np.median(pose[:, arm], axis=0)
    arm_scale = float(np.clip(np.sqrt(stride), 0.45, 1.0))
    pose[:, arm] = arm_center + arm_scale * (pose[:, arm] - arm_center)
    pose[:, arm[:, 1]] += np.deg2rad([wider_arm, -wider_arm])
    # 少量重定向原片有反张。用顺向屈膝作为这些帧的逆运动学初值。
    knees = 7 + geo.leg[:, 3]
    adjustment = np.where(pose[:, knees] < 0.0, 0.20 - pose[:, knees], 0.0)
    pose[:, knees] += adjustment
    pose[:, 7 + geo.leg[:, 0]] -= 0.5 * adjustment
    pose[:, 7 + geo.leg[:, 4]] -= 0.5 * adjustment
    if preserve_extension:
        max_error = fit_support_legs(geo, sample, pose, target, ankle_quat, new_floor)
    else:
        max_error = geo.fit_ankles(pose, target, ankle_quat, iterations=18)
    return (
        pose,
        src_t,
        dict(
            source_speed_m_s=original_speed,
            playback_rate=rate,
            stride_ratio=stride,
            arm_scale=arm_scale,
            shoulder_open_deg=wider_arm,
            stance_anchors=anchors,
            foot_tilt_flattening=flattening,
            tempo_exponent=tempo_exponent,
            preserve_extension=preserve_extension,
            pelvis_lift_m=float(np.median(pose[:, 2] - before_z)),
            ankle_position_error_mm=1000 * max_error,
        ),
    )


def quality(geo, ref, trace, extra):
    pose = poses_of(ref)
    vel = ref["root_lin_vel_w"]
    n = len(pose)
    feet, hands, sole, tilt, hand_gap = geo.inspect(pose, True)
    lo, hi = min(30, n // 7), n - min(20, n // 10)
    central = slice(lo, hi)
    status = (
        dict(
            reference_m_s=float(
                (vel[:, :2] * forward_axis(pose[:, 3:7])).sum(1).mean()
            ),
            reference_hand_gap_mm=(hand_gap.min(0) * 1000).tolist(),
            reference_foot_min_mm=(sole.min(0) * 1000).tolist(),
            reference_supported_fraction=float((sole.min(1) < 0.010).mean()),
            reference_tilt_p95_deg=float(np.percentile(tilt, 95)),
            reference_arm_correlation=correlation(feet, hands, pose, central),
            reference_joint_limits=bool(
                (
                    (pose[:, 7:] >= geo.limits[:, 0] - 1e-5)
                    & (pose[:, 7:] <= geo.limits[:, 1] + 1e-5)
                ).all()
            ),
            completed=bool(trace["completed"]),
        )
        | extra
    )
    if not trace["completed"]:
        return status, [lo, hi - 1]

    actual = trace["poses"][::4]
    fs, hs, zs, ts, gaps = geo.inspect(trace["poses"], True)
    fs, hs, zs, ts = [field[::4] for field in (fs, hs, zs, ts)]
    support = trace["force"] > 10
    load_changes = np.argwhere(support[1:] & ~support[:-1])
    axis = forward_axis(actual[lo, 3:7])
    last = [None, None]
    strikes = []
    for i, side in load_changes:
        if i < lo or i >= hi - 2 or not support[i + 2, side]:
            continue
        x = fs[i + 2, side, :2] @ axis
        if last[side] is None or x - last[side] > 0.02:
            if not strikes or strikes[-1] != side:
                strikes.append(int(side))
            last[side] = x
    dist = actual[hi - 1, :2] - actual[lo, :2]
    tangential = np.array([-axis[1], axis[0]])
    yaw = np.unwrap(heading(actual[:, 3:7]))
    lateral = actual[central, :2] @ tangential
    lateral -= np.linspace(lateral[0], lateral[-1], len(lateral))
    knee_deg = np.degrees(actual[1:, 7 + geo.leg[:, 3]][central])
    supported = support[central]
    swing = [(zs[1:, s][central])[~support[central, s]] for s in range(2)]
    status.update(
        tracked_m_s=float(trace["velocity"][central, 0].mean()),
        tracked_tilt_max_deg=float(ts[central].max()),
        tracked_hand_gap_mm=(gaps.min(0) * 1000).tolist(),
        tracked_arm_correlation=correlation(fs, hs, actual, central),
        tracked_swing_p90_mm=[
            float(1000 * np.percentile(z, 90)) if len(z) else 0.0 for z in swing
        ],
        slip_m_s=float(trace["slip"][central].mean()),
        flight_fraction=float((~support[central].any(1)).mean()),
        double_support_fraction=float(supported.all(1).mean()),
        tracked_knee_median_deg=np.median(knee_deg, axis=0).tolist(),
        tracked_pelvis_lateral_mm=float(
            1000 * np.ptp(np.percentile(lateral, [10, 90]))
        ),
        lateral_m=float(dist @ tangential),
        yaw_deg=float(np.degrees(yaw[hi - 1] - yaw[lo])),
        alternating_landings=[strikes.count(s) for s in range(2)],
    )
    return status, [lo, hi - 1]


def checks(stats, gear):
    required = {
        "参考均速": abs(stats["reference_m_s"] - gear) < 0.005,
        "参考限位": stats["reference_joint_limits"],
        "参考脚底": min(stats["reference_foot_min_mm"]) >= -11
        and stats["reference_supported_fraction"] >= 0.95,
        "参考手部间距": min(stats["reference_hand_gap_mm"]) >= 4,
        "踝位置": stats["ankle_position_error_mm"] <= 4.0,
        "全段跟踪": stats["completed"],
    }
    if stats["completed"]:
        required.update(
            {
                "实际速度": abs(stats["tracked_m_s"] - gear) <= max(0.030, gear * 0.15),
                "交替落脚": min(stats["alternating_landings"]) >= 2,
                "脚底滑移": stats["slip_m_s"] <= 0.040,
                "有效支撑": stats["flight_fraction"] <= 0.02,
                "实际手部间距": min(stats["tracked_hand_gap_mm"]) > 0.0,
                "躯干倾角": stats["tracked_tilt_max_deg"] <= 24.0,
                "实际摆脚": min(stats["tracked_swing_p90_mm"]) > 7.0,
                "行走方向": abs(stats["yaw_deg"]) <= 13
                and abs(stats["lateral_m"]) <= 0.20,
            }
        )
    return [name for name, passed in required.items() if not passed]


def generate(sources, work, gears):
    torch.set_num_threads(1)
    sim = Simulation(Path(cfg["initialize_from"]))
    geo = Geometry(sim.names)
    work.mkdir(parents=True, exist_ok=True)
    report = dict(checkpoint=cfg["initialize_from"], source_windows=sources, runs=[])
    for s, row in enumerate(sources, 1):
        with np.load(row["path"]) as z:
            if z["joint_names"].tolist() != sim.names:
                raise ValueError(f"关节顺序不同 {row['id']}")
            lo, hi = row["window"]
            raw = poses_of(z)[lo:hi].astype(float)
        for gear in gears:
            if gear > row["speed"] + 0.012:
                continue
            last = None
            for arm in (0, 5, 9):
                poses, t, updates = shape(raw, gear, geo, arm, preserve_extension=True)
                ref = reference(poses, sim.names)
                trace = sim.track(ref)
                metric, middle = quality(geo, ref, trace, updates)
                failed = checks(metric, gear)
                merit = (len(failed), max(0, 4 - min(metric["reference_hand_gap_mm"])))
                if last is None or merit < last[0]:
                    last = merit, ref, trace, t, metric, middle, failed
                if not set(failed) & {"参考手部间距", "实际手部间距"}:
                    break
            _, ref, trace, t, metric, middle, failed = last
            key = f"mocap_{round(gear * 100):02d}_{s:02d}"
            result = dict(
                clip_id=key,
                target_m_s=float(gear),
                source=row,
                variant=f"原片 {s}",
                frames=len(t),
                duration_s=(len(t) - 1) * DT,
                cruise_frames=middle,
                metrics=metric,
                failed_checks=failed,
            )
            write_candidate(work, result, ref, trace, t)
            report["runs"].append(result)
            write_json(work / "metrics.json", report)
            print(
                key,
                row["id"],
                round(gear, 2),
                metric.get("tracked_m_s"),
                metric.get("tracked_swing_p90_mm"),
                metric.get("tracked_hand_gap_mm"),
                failed,
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--gears", type=float, nargs="+", default=GEARS)
    args = p.parse_args()
    generate(json.loads(args.sources.read_text()), args.output, args.gears)
