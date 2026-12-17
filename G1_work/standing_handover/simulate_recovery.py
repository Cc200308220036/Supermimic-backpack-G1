"""同一起始站姿的四向跨步恢复试验。"""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import mujoco
import numpy as np

from .simulate import build_scene, drive_frame, drive_step, joint_feedback, lock_stance, rotation
from .standing_sequence import ORIGINAL_STANCE
from .robot_standing import DRIVE_DT
from .step_recovery import CONTROL_DT, MIN_CONTACT_N, FootContacts, RecoveryStep


PUSH_S = 0.2
SETTLE_S = 2.0
VERIFY_S = 1.0
OBSERVE_S = 7.0
DIRECTIONS = {"前": (1, 0), "后": (-1, 0), "左": (0, 1), "右": (0, -1)}


def tilt_deg(base):
    return float(np.rad2deg(np.arccos(np.clip(base[2, 2], -1.0, 1.0))))


class RecoveryTrials:
    def __init__(self):
        self.package, self.c, self.feet, self.data, official = build_scene()
        self.mode = official[:, 5].copy()
        self.model = self.c.model
        self.contacts = FootContacts(self.c)
        self.sequence = lock_stance(self.package, self.c, self.feet, self.data, official)
        state = joint_feedback(self.c, self.data, self.mode)
        first = self.sequence.plan.command(
            0, state, rotation(self.data.qpos[3:7]), self.data.sensor(self.c.gyro).data
        )
        np.testing.assert_array_equal(first, official)
        drive_frame(self.package, self.c, self.data, first)
        for _ in range(round(20 / self.package.dt)):
            change = self.sequence.phase == ORIGINAL_STANCE and self.sequence.original_result is not None
            command = self.stationary_command(self.sequence, change=change)
            drive_frame(self.package, self.c, self.data, command)
            loads = self.contacts.loads(self.data)
            if (
                self.sequence.phase == "验证目标站姿" and self.sequence.stable_since is not None
                and self.data.time - self.sequence.stable_since / 1e9 >= SETTLE_S
                and loads.min() >= MIN_CONTACT_N
            ):
                break
        else:
            raise RuntimeError("扰动前通用站姿未满足连续站稳条件")
        self.snapshot = mujoco.MjData(self.model)
        mujoco.mj_copyData(self.snapshot, self.model, self.data)
        self.torso = self.model.body("robot/torso_link").id

    def stationary_command(self, sequence, *, change=False):
        data, c = self.data, self.c
        state = joint_feedback(c, data, self.mode)
        base = rotation(data.qpos[3:7])
        gyro = data.sensor(c.gyro).data
        kinematics = self.package.geometry.separation(state[:, 0], base)
        sequence.update(state, base, gyro, round(data.time * 1e9), foot_separation=kinematics[0], change_stance=change)
        if sequence.restore_started_ns is not None:
            raise RuntimeError("仿真触发原站姿恢复")
        return sequence.plan.command(sequence.step, state, base, gyro, foot_kinematics=kinematics)

    def trial(self, label, force, direction):
        data, c = self.data, self.c
        mujoco.mj_copyData(data, self.model, self.snapshot)
        sequence = deepcopy(self.sequence, {id(self.package): self.package})
        recovery = RecoveryStep(c, data, self.feet, self.package)
        push = force * (recovery.heading @ direction)
        initial = data.site_xpos[self.feet].copy()
        start_time = data.time
        peak_tilt = tilt_deg(rotation(data.qpos[3:7]))
        peak_gyro = 0.0
        peak_joint_speed = 0.0
        peak_speed_joint = None
        stable_since = None
        above_load_since = None
        loaded_position = None
        loaded_at = None
        complete = False
        failure = None
        standing_feedback_rejection = None
        torque = None
        sample_count = round((PUSH_S + OBSERVE_S) / DRIVE_DT)
        for tick in range(sample_count + 1):
            elapsed = tick * DRIVE_DT
            try:
                mujoco.mj_forward(self.model, data)
                loads = self.contacts.loads(data)
                if tick % round(CONTROL_DT / DRIVE_DT) == 0:
                    torque = recovery.update(data, loads)
                base = rotation(data.qpos[3:7])
                tilt = tilt_deg(base)
                peak_tilt = max(peak_tilt, tilt)
                gyro = data.sensor(c.gyro).data
                gyro_speed = np.linalg.norm(gyro)
                peak_gyro = max(peak_gyro, gyro_speed)
                joint_speeds = np.abs(data.qvel[c.qvel])
                speed_index = int(np.argmax(joint_speeds))
                joint_speed = joint_speeds[speed_index]
                if joint_speed > peak_joint_speed:
                    peak_joint_speed = joint_speed
                    peak_speed_joint = c.layout["joint_names"][speed_index]
                if standing_feedback_rejection is None:
                    state = joint_feedback(c, data, self.mode)
                    violations = self.package.feedback_range_violations(state, base, gyro)
                    if violations:
                        standing_feedback_rejection = {"elapsed_s": elapsed, "violations": violations}
                if tilt > 30:
                    raise RuntimeError(f"骨盆倾角超过 30 度，实测 {tilt:.1f} 度")
                joint_q = data.qpos[c.qpos]
                lower, upper = self.package.hard_limits.T
                outside = np.flatnonzero((joint_q < lower - 0.005) | (joint_q > upper + 0.005))
                if outside.size:
                    index = outside[0]
                    name = c.layout["joint_names"][index]
                    raise RuntimeError(f"{name} 超出仿真关节范围，实测 {joint_q[index]:.3f} 弧度")
                if recovery.landing is not None and loaded_at is None:
                    if loads[recovery.swing] >= 0.12 * recovery.weight:
                        if above_load_since is None:
                            above_load_since = elapsed
                            loaded_position = data.site_xpos[self.feet[recovery.swing]].copy()
                        if elapsed - above_load_since >= 0.03 - 1e-9:
                            loaded_at = above_load_since
                    else:
                        above_load_since = None
                        loaded_position = None
                if (
                    elapsed >= PUSH_S and (loaded_at is not None or force == 0)
                    and tilt <= 5.0 and gyro_speed <= 0.2 and joint_speed <= 0.25
                    and np.linalg.norm(data.qvel[:2]) <= 0.04 and np.min(loads) >= MIN_CONTACT_N
                ):
                    if stable_since is None:
                        stable_since = elapsed
                    if elapsed - stable_since >= VERIFY_S - 1e-9:
                        complete = True
                        break
                else:
                    stable_since = None
                if tick == sample_count:
                    break
                data.xfrc_applied[self.torso, :2] = push if elapsed < PUSH_S else 0.0
                if torque is None:
                    if tick % round(self.package.dt / DRIVE_DT) == 0:
                        command = self.stationary_command(sequence)
                    drive_step(self.package, c, data, command)
                else:
                    data.ctrl[c.ctrl] = torque
                    mujoco.mj_step(self.model, data)
            except RuntimeError as error:
                failure = str(error)
                break
        mujoco.mj_forward(self.model, data)
        landing = recovery.landing[1] if recovery.landing else None
        final_feet = data.site_xpos[self.feet]

        def step_displacement(position):
            return None if position is None else recovery.heading.T @ (position - initial[recovery.swing])[:2]

        displacement = step_displacement(landing)
        if loaded_at is None:
            loaded_position = None
        loaded_displacement = step_displacement(loaded_position)
        final_displacement = step_displacement(None if recovery.swing is None else final_feet[recovery.swing])
        stepped = (
            loaded_at is not None and recovery.stance_load_at_liftoff >= 0.6 * recovery.weight
            and displacement @ direction >= 0.05 and final_displacement @ direction >= 0.03
        )
        return {
            "direction": label, "force_n": force,
            "applied_force_world_n": push.tolist(),
            "step_foot": None if recovery.swing is None else ("左", "右")[recovery.swing],
            "step_start_s": None if recovery.started is None else recovery.started - start_time,
            "transfer_start_s": None if recovery.transfer_started is None else recovery.transfer_started - start_time,
            "liftoff_s": None if recovery.liftoff is None else recovery.liftoff - start_time,
            "stance_load_at_liftoff_n": recovery.stance_load_at_liftoff,
            "peak_clearance_m": recovery.peak_clearance,
            "initial_feet_world_m": initial.tolist(),
            "target_world_m": None if recovery.target is None else recovery.target.tolist(),
            "landing_world_m": None if landing is None else landing.tolist(),
            "step_forward_left_m": None if displacement is None else displacement.tolist(),
            "landing_s": None if recovery.landing is None else recovery.landing[0] - start_time,
            "loaded_s": loaded_at,
            "loaded_world_m": None if loaded_position is None else loaded_position.tolist(),
            "loaded_forward_left_m": None if loaded_displacement is None else loaded_displacement.tolist(),
            "final_feet_world_m": final_feet.tolist(),
            "final_forward_left_m": None if final_displacement is None else final_displacement.tolist(),
            "peak_tilt_deg": peak_tilt,
            "peak_gyro_rad_s": float(peak_gyro),
            "peak_joint_speed_rad_s": float(peak_joint_speed),
            "peak_speed_joint": peak_speed_joint,
            "final_tilt_deg": tilt_deg(rotation(data.qpos[3:7])),
            "final_gyro_rad_s": float(np.linalg.norm(data.sensor(c.gyro).data)),
            "final_joint_speed_rad_s": float(np.max(np.abs(data.qvel[c.qvel]))),
            "fastest_final_joint": c.layout["joint_names"][int(np.argmax(np.abs(data.qvel[c.qvel])))],
            "final_horizontal_speed_m_s": float(np.linalg.norm(data.qvel[:2])),
            "final_load_n": self.contacts.loads(data).tolist() if failure is None else None,
            "recovery_after_push_s": None if not complete else stable_since - PUSH_S,
            "verified_through_s": float(elapsed),
            "passed": bool(complete and (recovery.swing is None if force == 0 else stepped)),
            "failure": failure,
            "standing_feedback_rejection": standing_feedback_rejection,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", default=40.0, type=float, help="各方向相同的水平推力，单位牛")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.force) or args.force <= 0:
        parser.error("推力应为有限的正数")
    simulation = RecoveryTrials()
    report = {
        "reference": simulation.package.reference_name,
        "settled_at_s": simulation.snapshot.time,
        "push_s": PUSH_S, "settle_s": SETTLE_S, "verify_s": VERIFY_S,
        "observe_after_push_s": OBSERVE_S,
        "simulation_step_s": DRIVE_DT, "recovery_control_step_s": CONTROL_DT,
        "weight_n": simulation.model.body_subtreemass[simulation.c.anchor] * -simulation.model.opt.gravity[2],
        "trials": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for label, vector in {"无外力": (0, 0), **DIRECTIONS}.items():
        row = simulation.trial(label, 0.0 if label == "无外力" else args.force, np.array(vector))
        print(json.dumps(row, ensure_ascii=False), flush=True)
        report["trials"].append(row)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return 0 if all(row["passed"] for row in report["trials"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
