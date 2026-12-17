"""用 A021 的逐物理步复现和力矩上限对照定位失稳起点。"""

from contextlib import ExitStack
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "fall-analysis"
RAW = OUTPUT / "replay-unlimited"
CAPPED = OUTPUT / "replay-force-capped"
ORIGINAL = HERE / "endpoint-repair/unrestricted-motion"
REFERENCE = ORIGINAL.parent / "walk_forward_start_001__A021_adjusted.npz"


def read_report(folder):
    return json.loads((folder / "summary.json").read_text())


def consecutive_ranges(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int))).reshape(-1, 2)


def run():
    original, raw, capped = map(read_report, (ORIGINAL, RAW, CAPPED))
    assert raw["events"] == original["events"] == capped["events"][:-1]
    assert raw["recorded_play_samples"] == capped["recorded_play_samples"] == 248
    assert capped["end_standing"]["continuous_standing_s"] == 3
    assert capped["end_standing"]["external_support_zero"]
    assert capped["unrestricted_motion"]["first_nonfoot_ground_contact"] is None
    with ExitStack() as stack:
        def load(path):
            return stack.enter_context(np.load(path, allow_pickle=False))

        reference = load(REFERENCE)
        trace = load(RAW / "measurements.npz")
        previous = load(ORIGINAL / "measurements.npz")
        capped_trace = load(CAPPED / "measurements.npz")
        steps = load(RAW / "physics-steps.npz")
        capped_steps = load(CAPPED / "physics-steps.npz")
        standing = load(HERE.parents[1] / "standing_handover_fixed/assets/standing.npz")
        motor_limits = json.loads((HERE.parents[2] / "checkpoint_test/configs/live_limits.a483.json").read_text())
        np.testing.assert_array_equal(trace["qpos"], previous["qpos"])
        np.testing.assert_array_equal(trace["qvel"], previous["qvel"])
        np.testing.assert_array_equal(steps["frame"], capped_steps["frame"])

        frame = steps["frame"]
        time = steps["time_s"] - steps["time_s"][0]
        ankle = steps["joint_names"].tolist().index("right_ankle_pitch_joint")
        torque = steps["actuator_torque_nm"][:, ankle]
        capped_torque = capped_steps["actuator_torque_nm"][:, ankle]
        speed_before = steps["speed_before_rad_s"][:, ankle]
        speed = steps["speed_after_rad_s"][:, ankle]
        capped_speed = capped_steps["speed_after_rad_s"][:, ankle]
        ankle_torque_limit = min(np.abs(standing["torque_limits"][ankle]).min(),
                                 motor_limits["max_motor_torque_nm"])
        torque_exceeded = np.flatnonzero(np.abs(torque) > ankle_torque_limit)[0]
        first_difference = np.flatnonzero(np.any(np.abs(steps["speed_after_rad_s"]
                                                       - capped_steps["speed_after_rad_s"]) > 1e-8, axis=1))[0]
        np.testing.assert_array_equal(np.flatnonzero(steps["actuator_torque_nm"][first_difference]
                                                     != capped_steps["actuator_torque_nm"][first_difference]), [ankle])
        speed_exceeded = np.flatnonzero(np.abs(speed) > 5)[0]
        reversals = consecutive_ranges(speed_before * speed < 0)
        onset, oscillation_end = next((start, end) for start, end in reversals if end - start >= 10)
        playing = np.flatnonzero(trace["phase"] == "原速执行动作")
        capped_playing = np.flatnonzero(capped_trace["phase"] == "原速执行动作")
        loads = trace["foot_load_n"][playing]
        no_support = np.flatnonzero(loads.max(axis=1) < 1)[0]
        contact = raw["unrestricted_motion"]["first_nonfoot_ground_contact"]
        hit = int(np.argmin(np.abs(trace["time_s"][playing] - contact["time_s"])))

        def tilt(trajectory, indices):
            rotations = Rotation.from_quat(trajectory["qpos"][indices, 3:7], scalar_first=True).as_matrix()
            return np.rad2deg(np.arccos(np.clip(rotations[:, 2, 2], -1, 1)))

        raw_tilt = tilt(trace, playing)
        capped_tilt = tilt(capped_trace, capped_playing)
        summary = {
            "first_right_ankle_software_torque_limit_crossing": {
                "frame": int(frame[torque_exceeded]),
                "elapsed_s_after_step": round(float(time[torque_exceeded] + .002), 3),
                "torque_nm": float(torque[torque_exceeded]), "threshold_nm": float(ankle_torque_limit),
            },
            "first_force_cap_difference": {
                "frame": int(frame[first_difference]), "elapsed_s": round(float(time[first_difference]), 3),
                "raw_torque_nm": float(torque[first_difference]),
                "capped_torque_nm": float(capped_torque[first_difference]),
                "position_target_deg": float(np.rad2deg(steps["position_target_rad"][first_difference, ankle])),
                "reference_angle_deg": float(np.rad2deg(reference["joint_pos"][frame[first_difference]-1, ankle])),
            },
            "first_right_ankle_speed_over_5_rad_s": {
                "frame": int(frame[speed_exceeded]), "elapsed_s_after_step": round(float(time[speed_exceeded] + .002), 3),
                "speed_rad_s": float(speed[speed_exceeded]),
            },
            "first_sustained_right_ankle_speed_reversal": {
                "frame": int(frame[onset]), "elapsed_s": round(float(time[onset]), 3),
                "consecutive_physics_steps": int(oscillation_end - onset),
                "step_duration_s": .002,
                "first_speed_rad_s": float(speed_before[onset]),
                "last_speed_magnitude_rad_s": float(abs(speed[oscillation_end - 1])),
                "damping_gain_nm_s_per_rad": float(steps["kd"][onset, ankle]),
            },
            "first_both_feet_unloaded": {"frame": int(no_support + 1), "elapsed_s": round(no_support * .02, 3),
                                          "pelvis_tilt_deg": float(raw_tilt[no_support])},
            "first_nonfoot_ground_contact": {"frame": hit + 1, "elapsed_s": round(hit * .02, 3),
                                             "geometries": contact["geometries"]},
            "force_capped_comparison": {
                "right_ankle_peak_speed_rad_s": float(np.abs(capped_speed).max()),
                "right_ankle_peak_torque_nm": float(np.abs(capped_torque).max()),
                "travel_m": capped["walking_displacement_m"],
                "standing_s": capped["end_standing"]["continuous_standing_s"],
                "minimum_foot_load_n_while_standing": capped["end_standing"]["minimum_foot_load_n"],
            },
        }
        (OUTPUT / "diagnosis.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

        plt.rcParams.update({"font.family": ["Droid Sans Fallback", "DejaVu Sans"], "axes.unicode_minus": False})
        fig, axes = plt.subplots(3, 1, figsize=(9, 8), layout="constrained")
        colors = ("#b33d28", "#00776b")
        x = 1 + time / .02
        show = (x >= 50) & (x <= 57)
        axes[0].plot(x[show], speed[show], color=colors[0], label="取消执行器力矩上限")
        axes[0].plot(x[show], capped_speed[show], color=colors[1], label="恢复执行器力矩上限")
        axes[0].axvline(1 + time[onset] / .02, color="0.55", linestyle="--")
        axes[0].set(xlabel="参考帧号，含帧内物理步", ylabel="右踝俯仰速度\n（弧度/秒）")
        axes[0].legend(loc="upper left", frameon=False)
        frames = np.arange(1, hit + 2)
        axes[1].plot(frames, loads[:hit+1, 0], label="左脚", color="#3554a0")
        axes[1].plot(frames, loads[:hit+1, 1], label="右脚", color="#c87616")
        axes[1].set(ylabel="双脚法向力\n（牛）")
        axes[1].legend(loc="upper right", frameon=False)
        axes[2].plot(frames, raw_tilt[:hit+1], color=colors[0])
        axes[2].plot(frames, capped_tilt[:hit+1], color=colors[1])
        axes[2].set(xlabel="参考帧号", ylabel="骨盆倾角\n（度）")
        for axis in axes[1:]:
            for mark in (53, no_support+1, hit+1):
                axis.axvline(mark, color="0.6", linestyle="--", linewidth=1)
            axis.set_xlim(1, hit + 2)
            axis.set_xticks([1, 20, 40, 53, no_support+1, 80, 100, hit+1])
        for axis in axes:
            axis.grid(alpha=.15)
            axis.spines[["top", "right"]].set_visible(False)
        fig.suptitle("A021 仿真摔倒复现", x=.055, ha="left")
        fig.savefig(OUTPUT / "fall-timeline.png", dpi=150)
        plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
