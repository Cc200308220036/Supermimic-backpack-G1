"""Compare the planned step with the guarded MuJoCo playback."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np


def persistent_start(time, mask, duration):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    for start, after in edges.reshape(-1, 2):
        if time[after - 1] - time[start] >= duration - 1e-8:
            return start
    return None


def main(case):
    report = json.loads((case / "report.json").read_text())
    with np.load(case / "reference.npz", allow_pickle=False) as reference:
        planned = reference["foot_xyz_w"]
        reference_soles = reference["foot_sole_z_m"]
        reference_com = reference["com_xyz_w"]
        stages = reference["phase"]
        supports = reference["support_side"]
        a483_index = reference["a483_frames_zero_based"]
    with np.load(case / "trace.npz", allow_pickle=False) as trace:
        samples, controls, qpos = trace["samples"], trace["controls"], trace["qpos"]
    first_control = np.flatnonzero(controls[:, 3] >= 0)[0]
    pressed_at = controls[first_control, 0]
    start = np.searchsorted(samples[:, 0], pressed_at - 1e-8)
    time = samples[start:, 0] - pressed_at
    # Record the last command in force over the completed physics step.
    control_indices = np.searchsorted(controls[:, 0], samples[start:, 0] - 1e-8) - 1
    frame = np.maximum(0, controls[control_indices, 3].astype(int))
    tilt, speed, joints = samples[start:, 5], samples[start:, 8], samples[start:, 9]
    feet = samples[start:, 12:18].reshape(-1, 2, 3)
    loads = samples[start:, 2:4]
    roots = qpos[start:, :3]
    shift = 1000 * np.linalg.norm(feet[:, :, :2] - feet[0, :, :2], axis=2)
    foot_difference = 1000 * np.linalg.norm(feet[:, :, :2] - planned[frame, :, :2], axis=2)
    right_target = planned[a483_index[0], 1, :2]
    right_landing_error = 1000 * np.linalg.norm(feet[:, 1, :2] - right_target, axis=1)
    active_swing = supports[frame] >= 0
    low_load = loads <= 10
    side = ["左脚", "右脚"]

    def snapshot(i):
        return dict(
            relative_time_s=float(time[i]), reference_frame=int(frame[i]+1),
            stage=str(stages[frame[i]]), pelvis_xyz_m=roots[i].tolist(),
            pelvis_tilt_deg=float(tilt[i]), pelvis_angular_speed_rad_s=float(speed[i]),
            max_joint_speed_rad_s=float(joints[i]), foot_xyz_m=feet[i].tolist(),
            feet_horizontal_shift_mm=shift[i].tolist(), foot_load_N=loads[i].tolist(),
            foot_height_change_mm=(1000 * (feet[i, :, 2] - feet[0, :, 2])).tolist(),
            foot_reference_xyz_m=planned[frame[i]].tolist(),
            horizontal_error_to_reference_mm=foot_difference[i].tolist(),
            right_foot_error_to_a483_first_frame_mm=float(right_landing_error[i]),
        )

    gyro_start = persistent_start(time, speed > .30, .10)
    releases = [persistent_start(time, low_load[:, i], .04) for i in range(2)]
    right_swing_frames = np.flatnonzero((stages == "右脚换位落脚") & (np.arange(len(stages)) < a483_index[0]))
    returned_right_contact = None
    if len(right_swing_frames):
        returned_right_contact = persistent_start(
            time, (frame > right_swing_frames[-1]) & (loads[:, 1] >= 30), .04
        )
    support_lift = [
        persistent_start(time, (supports[frame] == i) & low_load[:, i], .04)
        for i in range(2)
    ]
    ground_drift = []
    for foot in range(2):
        was_plant = (loads[:, foot] > 10) & ((supports[frame] == foot) | (supports[frame] == -1))
        boundaries = np.flatnonzero(np.diff(np.r_[False, was_plant, False]))
        tracking_shift = np.zeros(len(time))
        for planted, after in boundaries.reshape(-1, 2):
            actual_delta = feet[planted:after, foot, :2] - feet[planted, foot, :2]
            planned_delta = planned[frame[planted:after], foot, :2] - planned[frame[planted], foot, :2]
            tracking_shift[planted:after] = np.linalg.norm(actual_delta - planned_delta, axis=1)
        i = persistent_start(time, tracking_shift >= .005, .04)
        ground_drift.append(None if i is None else snapshot(i))

    changes = np.r_[0, np.flatnonzero(stages[1:] != stages[:-1]) + 1, len(stages)]
    segments = []
    for first, after in zip(changes[:-1], changes[1:], strict=True):
        take = (frame >= first) & (frame < after)
        actual = None
        if take.any():
            executed_feet = feet[take]
            actual = dict(
                max_tilt_deg=float(tilt[take].max()),
                max_pelvis_speed_rad_s=float(speed[take].max()),
                max_feet_travel_mm=(1e3*np.linalg.norm(executed_feet[:, :, :2] - executed_feet[0, :, :2],
                                                      axis=2).max(axis=0)).tolist(),
                support_load_min_N=loads[take].min(axis=0).tolist(),
            )
        planned_support = int(supports[first])
        segments.append(dict(
            name=str(stages[first]), first_frame=int(first+1), last_frame=int(after),
            planned_support_side=None if planned_support < 0 else side[planned_support],
            peak_sole_height_mm=(1e3*reference_soles[first:after].max(axis=0)).tolist(),
            planned_last_foot_xyz_m=planned[after-1].tolist(),
            planned_center_of_mass_shift_mm=(1e3*(reference_com[after-1]-reference_com[first])).tolist(),
            actual=actual,
        ))
    result = dict(
        completed=report["completed"], pelvis_gyro_onset=None if gyro_start is None else snapshot(gyro_start),
        onset_definition="骨盆角速度连续 0.10 秒高于 0.30 弧度/秒",
        sustained_foot_unload=[None if i is None else snapshot(i) for i in releases],
        foot_unload_definition="足端法向接触力连续 0.04 秒不高于 10 牛",
        unexpected_planned_support_unload=[None if i is None else snapshot(i) for i in support_lift],
        stance_foot_drift=ground_drift,
        foot_drift_definition="足端接触力高于 10 牛、相对计划水平位移偏差连续 0.04 秒达到 5 毫米",
        observed_planned_step_frames=int(np.unique(frame[active_swing]).size),
        right_contact_after_step=None if returned_right_contact is None else snapshot(returned_right_contact),
        first_a483_frame=int(a483_index[0]+1), last_a483_frame=int(a483_index[-1]+1),
        start=snapshot(0), stop=None if report["stop"] is None else snapshot(-1),
        end=snapshot(-1), segments=segments,
    )
    (case / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")

    font = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
    if Path(font).is_file():
        font_manager.fontManager.addfont(font)
        plt.rcParams.update({"font.family": ["Droid Sans Fallback", "DejaVu Sans"]})
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True, layout="constrained")
    colors = ["#24677e", "#ac4c32"]
    axes[0].plot(time, speed, color="#194953", label="实测角速度")
    axes[0].axhline(2, lw=1, ls=":", color="#ad4232", label="保护上限")
    axes[0].set_ylabel("骨盆角速度（弧度/秒）")
    tilt_axis = axes[0].twinx()
    tilt_axis.plot(time, tilt, color="#765788", alpha=.7, ls="--", label="实测倾角")
    tilt_axis.set_ylabel("倾角（度）")
    tilt_axis.set_ylim(0, max(8, tilt.max() * 1.1))
    if gyro_start is not None:
        axes[0].scatter(time[gyro_start], speed[gyro_start], s=32, zorder=3, color="#765788")
        axes[0].annotate(f"第 {frame[gyro_start]+1} 帧出现持续摆动",
                         (time[gyro_start], speed[gyro_start]), xytext=(-5, 16),
                         textcoords="offset points", ha="right", fontsize=9)
    for i, color in enumerate(colors):
        axes[1].plot(time, shift[:, i], color=color, label=side[i])
        axes[2].plot(time, loads[:, i], color=color, label=side[i])
        axes[3].plot(time, (feet[:, i, 2]-feet[0, i, 2])*1e3, color=color, label=side[i]+"实测")
        axes[3].plot(time, (planned[frame, i, 2]-planned[0, i, 2])*1e3,
                     color=color, alpha=.7, ls="--", label=side[i]+"参考")
    axes[1].set_ylabel("脚位水平变化（毫米）")
    axes[2].set_ylabel("足底法向接触力（牛）")
    axes[3].set_ylabel("脚位高度变化（毫米）")
    axes[3].set_xlabel("R1+X 后时间（秒）")
    right = time[-1] + .10
    for axis in axes:
        axis.set_xlim(0, right)
        axis.grid(axis="y", alpha=.22)
        axis.legend(loc="upper left", fontsize=9, ncol=4)
        for seg in segments:
            if seg["planned_support_side"] is not None:
                applied = (frame >= seg["first_frame"] - 1) & (frame < seg["last_frame"])
                if applied.any():
                    axis.axvspan(time[applied][0], time[applied][-1], alpha=.10, color="#639393")
        for check in report.get("left_support_waits", []):
            if check["confirmed"]:
                axis.axvline(check["checked_at_s"] - pressed_at, color="#499266", lw=.9, ls=":")
        if report["stop"] is not None:
            axis.axvline(time[-1], color="#992e20", lw=1, ls="--", alpha=.75)
    title = "A076 → A483 → A076　零承托换步仿真"
    fig.suptitle(title, x=.05, ha="left", fontsize=16, fontweight="bold")
    fig.savefig(case / "pelvis_and_feet.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", type=Path)
    main(parser.parse_args().case)
