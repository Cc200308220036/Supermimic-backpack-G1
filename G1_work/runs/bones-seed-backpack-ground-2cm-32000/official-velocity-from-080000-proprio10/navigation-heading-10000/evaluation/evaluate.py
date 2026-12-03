"""按上轮的仿真条件评估本轮的两个保存点。"""
import argparse
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parents[1] / "navigation-mixed-50000/evaluation-20261203"
sys.path.insert(0, str(PREVIOUS))

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

import evaluate_speed
import evaluate_posture
import evaluate_gait as gait
from compare_finalists import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("posture", "controls", "videos"))
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    weights = {}
    for path in args.checkpoints:
        meta = json.loads((path / "metadata.json").read_text())
        step = int(path.name.removeprefix("step-"))
        assert meta["initial_step"] == 205000 and meta["continuation_steps"] == step
        assert meta["runner"]["straight_heading_weight"] == 0.25
        weights[path.name] = path.resolve()
    if args.mode == "posture":
        evaluate_posture.main(weights, OUT)
        model, controller, feet = gait.scene()
        with np.load(gait.STANDING_POSE) as stance:
            for label, path in weights.items():
                session = ReferenceEvaluator(onnx.load(str(path / "policy_velocity.onnx")))
                result = gait.equal_speed(model, controller, feet, stance, session)
                evaluate_speed.write_report(OUT / f"{label}-equal-speed.json", result)
    else:
        assert list(weights) == ["step-005000", "step-010000"]
        if args.mode == "controls":
            evaluate_speed.main(weights, OUT)
        else:
            model, _, _ = gait.scene()
            render(model, OUT, tuple(weights), ("5 千轮", "1 万轮"))


if __name__ == "__main__":
    main()
