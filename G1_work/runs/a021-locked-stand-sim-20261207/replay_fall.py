"""复现 A021 摔倒，逐物理步记录关节速度、目标和力矩。"""

import argparse
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

import run
from standing_handover_fixed import a483


REFERENCE = run.HERE / "endpoint-repair/walk_forward_start_001__A021_adjusted.npz"


def replay(output, *, cap_actuator_force):
    step = mujoco.mj_step
    original_align = run.align_sim.run
    predicted_torque = run.align_sim.predicted_torque
    frames = []
    samples = []
    pose_idx = velocity_idx = actuator_idx = None
    original_actuator_limits = original_joint_force_limits = None
    phase = frame_time = command = None

    def align_with_observer(**options):
        observer = options["on_frame"]

        def on_frame(model, data, current_phase, travel, label):
            nonlocal pose_idx, velocity_idx, actuator_idx, original_actuator_limits, original_joint_force_limits
            nonlocal phase, frame_time
            if actuator_idx is None:
                joints = np.array([model.joint(f"robot/{name}").id for name in a483.NAMES])
                pose_idx = model.jnt_qposadr[joints]
                velocity_idx = model.jnt_dofadr[joints]
                actuator_idx = np.array([np.flatnonzero(model.actuator_trnid[:, 0] == j).item() for j in joints])
                original_actuator_limits = model.actuator_forcelimited.copy()
                original_joint_force_limits = model.jnt_actfrclimited.copy()
                np.testing.assert_array_equal(model.actuator_gainprm[actuator_idx, 0], 1.)
            observer(model, data, current_phase, travel, label)
            if current_phase == a483.PLAY:
                frames.append(float(data.time))
                if cap_actuator_force:
                    model.actuator_forcelimited[:] = original_actuator_limits
                    model.jnt_actfrclimited[:] = original_joint_force_limits
            phase = current_phase
            frame_time = float(data.time)

        return original_align(**dict(options, on_frame=on_frame))

    def capture_command(frame, state):
        nonlocal command
        command = frame
        return predicted_torque(frame, state)

    def capture_step(model, data):
        if phase != a483.PLAY:
            step(model, data)
            return
        time = float(data.time)
        speed = data.qvel[velocity_idx].copy()
        q = data.qpos[pose_idx].copy()
        torque = data.ctrl[actuator_idx].copy()
        step(model, data)
        samples.append((time, frame_time, len(frames), q, speed, data.qvel[velocity_idx].copy(),
                        torque, data.actuator_force[actuator_idx].copy(), command[:, 0].copy(),
                        command[:, 2].copy(), command[:, 3].copy()))

    with (patch.object(run.align_sim, "run", align_with_observer),
          patch.object(run.align_sim, "predicted_torque", capture_command), patch.object(mujoco, "mj_step", capture_step)):
        run.run(output, harness_loaded_at_handover=False, bundle_standing=True, reference=REFERENCE,
                skip_initial_standing=True, unrestricted_motion=True)
    names = ("time_s", "command_time_s", "frame", "position_rad", "speed_before_rad_s", "speed_after_rad_s",
             "command_torque_nm", "actuator_torque_nm", "position_target_rad", "kp", "kd")
    np.savez_compressed(output / "physics-steps.npz", joint_names=a483.NAMES,
                        actuator_force_limit_enabled=cap_actuator_force,
                        **dict(zip(names, map(np.asarray, zip(*samples, strict=True)), strict=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cap-actuator-force", action="store_true")
    args = parser.parse_args()
    replay(args.output, cap_actuator_force=args.cap_actuator_force)
