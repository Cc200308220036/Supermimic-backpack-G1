"""在三个标定键位或原有网格上，用实际有效按压时的角度核对参考姿势。"""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
from env.reference_pose import ReferencePose
from env.task_state import Stage
from scripts.eval_sim2sim_grid import NativeTrial


def evaluate(weights, reference, grid):
    torch.set_num_threads(1)
    trial = NativeTrial(weights, firm_stop=True)
    poses = ReferencePose(reference, "cpu")
    with np.load(reference) as data:
        calibrated = data["targets"]
        names = data["names"].tolist()
    points = (
        calibrated
        if not grid
        else product(
            np.linspace(0.28, 0.58, 4),
            np.linspace(-0.35, 0.25, 5),
            np.linspace(-0.35, 0.60, 7),
        )
    )
    records = []
    for point in points:
        measured = []

        def capture(data, time, stage, force, drift, truth, trigger, reason):
            if not measured and truth is not None:
                measured.append((data.qpos[trial.pos].copy(), float(data.qpos[2])))

        result = trial.run(point, "force", on_frame=capture)
        if measured:
            h = torch.tensor([point[2]], dtype=torch.float)
            target = poses.at(h, torch.full((1,), Stage.PUSH), h * 0, h * 0)[0].numpy()
            current, press_height = measured[0]
            error = np.rad2deg(np.abs(current - target))
            result.update(
                press_pelvis_height_m=press_height,
                mae_body_deg=float(error[:22].mean()),
                mae_all_deg=float(error.mean()),
                mae_right_arm_deg=float(error[22:].mean()),
                press_joints_deg=np.rad2deg(current).tolist(),
                reference_joints_deg=np.rad2deg(target).tolist(),
            )
        records.append(result)
    return dict(
        iteration=trial.policy.step.iteration,
        weights=str(weights.resolve()),
        joint_names=names,
        success=sum(r["success"] for r in records),
        physical_press=sum(r["physical_press"] for r in records),
        points=len(records),
        records=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grid", action="store_true")
    args = parser.parse_args()
    report = evaluate(args.weights, args.reference, args.grid)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["iteration"], report["success"], "/", report["points"], flush=True)
