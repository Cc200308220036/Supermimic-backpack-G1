"""在同一组中高位键位比较实际节奏、指令跳变和双臂姿态。"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from env.arm_trajectory import ArmTrajectory
from env.task_state import Stage
from scripts.eval_sim2sim_grid import NativeTrial


def measure(trial, ref, point, mode):
    previous = trial.pose[trial.pos][15:].copy()
    stage = Stage.APPROACH
    ticks = [0] * 4
    jump = 0.0
    peak_speed = 0.0
    peak_errors = None
    path_errors = []
    height_mix = np.clip(
        (point[2] - ref.targets[0, 2].item())
        / (ref.targets[1, 2] - ref.targets[0, 2]).item(),
        0.0,
        1.0,
    )
    nominal_peak = (
        float(np.interp(height_mix, [0, 1], ref.events[:, 1].numpy())) * ref.dt
    )
    angles = ref.frames[torch.arange(2), ref.events[:, 1]].numpy()
    press_pose = (1 - height_mix) * angles[0] + height_mix * angles[1]
    target = torch.tensor([point], dtype=torch.float32)

    def capture(data, time, after, force, drift, truth, trigger, reason):
        nonlocal previous, stage, jump, peak_errors, peak_speed
        command = data.ctrl[trial.ctrl][15:]
        jump = max(jump, float(np.rad2deg(abs(command[7:] - previous[7:])).max()))
        previous = command.copy()
        peak_speed = max(
            peak_speed, float(np.rad2deg(abs(data.qvel[trial.vel[22:]])).max())
        )
        arms = data.qpos[trial.pos][15:]
        waypoint, _ = ref.sample(
            target, torch.tensor([int(stage)]), torch.tensor([ticks[stage]])
        )
        error = np.rad2deg(abs(arms - waypoint[0].numpy()))
        path_errors.append([error[:7].mean(), error[7:].mean()])
        if truth is not None and peak_errors is None:
            error = np.rad2deg(abs(arms - press_pose))
            peak_errors = [float(error[:7].mean()), float(error[7:].mean())]
        ticks[stage] += 1
        stage = after

    result = trial.run(point, mode, on_frame=capture)
    return dict(
        **result,
        nominal_press_s=nominal_peak,
        phase_s=[k * ref.dt for k in ticks],
        max_right_command_step_deg=jump,
        max_right_joint_speed_deg_s=peak_speed,
        press_arm_mae_deg=peak_errors,
        path_arm_mae_deg=np.mean(path_errors, axis=0).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--mode", choices=("force", "travel"), default="force")
    args = parser.parse_args()
    torch.set_num_threads(1)
    trial = NativeTrial(args.weights, firm_stop=True)
    ref = ArmTrajectory("cpu")
    points = ((0.486, -0.035, 0.005), (0.486, 0.120, 0.005), (0.400, -0.070, 0.522))
    if args.grid:
        points = product(
            np.linspace(0.28, 0.58, 4),
            np.linspace(-0.35, 0.25, 5),
            np.linspace(-0.35, 0.60, 7)[2:],
        )
    records = [measure(trial, ref, list(point), args.mode) for point in points]
    result = dict(
        iteration=trial.policy.step.iteration,
        weights=str(args.weights.resolve()),
        success=sum(r["success"] for r in records),
        points=len(records),
        records=records,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["iteration"], result["success"], "/", len(records))


if __name__ == "__main__":
    main()
