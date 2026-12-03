"""同实速比较支撑膝与摆动膝，再从已保存姿态制作同步回放。"""
from contextlib import ExitStack
import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

from evaluate_speed import OUT, paths, write_report
import evaluate_gait as gait
import record


def main():
    model,controller,feet = gait.scene()
    results = {}
    checkpoints = paths()
    with np.load(gait.STANDING_POSE) as stance:
        for label in ("parent", "step-040000", "step-045000", "step-050000"):
            graph = onnx.load(str(checkpoints[label]/"policy_velocity.onnx"))
            results[label] = gait.equal_speed(model,controller,feet,stance,ReferenceEvaluator(graph))
    write_report(OUT/"equal-speed.json",results)
    render(model, OUT, ("step-040000", "step-050000"), ("4 万轮", "5 万轮"))


def render(model, output, groups, names):
    record.OUT = output
    record.GROUPS = groups
    record.NAMES = names
    goals, phase = gait.navigation()
    raw = dict(goal=goals, phase=phase)
    paired = []
    from json import loads
    stats = loads((output/(groups[1]+"-posture.json")).read_text())["paired"]
    with ExitStack() as stack:
        for label in groups:
            arr = stack.enter_context(np.load(output/(label+"-replay.npz")))
            for key in ("qpos","velocity","force"):
                raw[label+"_"+key] = arr[key]
            for i in range(3):
                ref = arr[f"reference{i}"]
                if label==groups[0]:
                    raw[f"clip{i}_reference"] = ref
                    paired.append(stats[i])
                else:
                    np.testing.assert_array_equal(ref,raw[f"clip{i}_reference"])
                raw[f"clip{i}_{label}"] = arr[f"clip{i}"]
        record.examples(model,raw,{"paired":paired})
        record.navigation(model,raw)


if __name__ == "__main__":
    main()
