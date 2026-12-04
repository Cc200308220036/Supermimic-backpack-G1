"""对指定站姿续训的保存点，复用上轮部署回放、六档直行和停车测试。"""

import argparse
import json
from pathlib import Path

import numpy as np

import arms
import straight
import summarize


def arm_phases(trajectory, model, controller):
    names = controller.layout["joint_names"]
    ids = [names.index(f"{side}_{joint}_joint")
           for joint in ("wrist_roll", "elbow") for side in ("left", "right")]
    with np.load(trajectory) as data:
        actual = np.rad2deg(data["qpos"][:, controller.qpos[ids]])
        target = np.rad2deg(data["target"][:, ids])
        bend = arms.geometry(model, data["qpos"])[0][:, [0, 5]]
    phases = {}
    for label, start, end in (("零速站立", 0, 75), ("起步", 75, 125),
                              ("持续慢走", 175, 225), ("行走中加速", 275, 325),
                              ("行走中减速", 525, 575)):
        phases[label] = {
            "initial_actual_deg": actual[start].tolist(),
            "half_second_actual_deg": actual[start + 25].tolist(),
            "half_second_target_deg": target[start + 24].tolist(),
            "end_actual_deg": actual[end].tolist(),
            "end_target_deg": target[end - 1].tolist(),
            "mean_actual_deg": actual[start + 1:end + 1].mean(0).tolist(),
            "mean_target_deg": target[start:end].mean(0).tolist(),
            "mean_geometric_elbow_deg": bend[start + 1:end + 1].mean(0).tolist(),
        }
    phases["零速站立"]["peak_abs_wrist_change_deg"] = np.abs(actual[:76, :2] - actual[0, :2]).max(0).tolist()
    phases["零速站立"]["one_second_actual_deg"] = actual[50].tolist()
    phases["零速站立"]["one_second_target_deg"] = target[49].tolist()
    return phases


def compare(run, step=None):
    if step is None:
        checkpoints = sorted(p.parent for p in (run / "checkpoints").glob("step-*/metadata.json")
                             if p.parent.name[5:].isdigit())
    else:
        checkpoints = [run / "checkpoints" / f"step-{step:06d}"]
    if not checkpoints:
        raise ValueError(f"运行目录中尚无完整保存点 {run}")
    for ckpt in checkpoints:
        meta = json.loads((ckpt / "metadata.json").read_text())
        if Path(meta["initialize_from"]).resolve() != arms.parent or not meta["runner"]["standing_pose"]:
            raise ValueError(f"核对父权重及站姿设置 {ckpt}")
    output = run / "evaluation"
    if step is not None:
        output = output / checkpoints[0].name
    output.mkdir(exist_ok=True, parents=True)
    gears = (0.30, 0.50, 0.75) if meta["runner"].get("velocity_encoder_only") else ()
    arms.main(checkpoints, output, start_gears=gears)
    straight.main(checkpoints, output, repeat_parent=False)
    summarize.main(output, highlight=checkpoints[-1].name)

    old = arms.OUT
    model, controller, _ = arms.gait.scene()
    result = {
        "腕肘角顺序": ["左腕绕前臂", "右腕绕前臂", "左肘关节", "右肘关节"],
        "单位": "角度为度，侧偏为米，速度为米/秒。目标角取产生该步末实测姿态的上一控制输出。",
        "models": {},
    }
    controls = [("原四万轮", old, arms.parent.name), ("上轮手臂两千轮", old, "step-002000")]
    if meta["runner"]["expanded_phase"] == "wrist-heading":
        design = json.loads((run / "训练参数.json").read_text())
        previous = old.parent / design["wrist_heading"]["comparison_run"] / "evaluation"
        controls.append(("上轮站姿两千轮", previous, "step-002000"))
    for label, folder, name in controls + [(p.name, output, p.name) for p in checkpoints]:
        stops = json.loads((folder / (name + "-stops.json")).read_text())
        course = json.loads((folder / "straight-summary.json").read_text())[name]
        result["models"][label] = {
            "arms": arm_phases(folder / (name + "-arms.npz"), model, controller),
            "原口径手臂误差": json.loads((folder / "arm-measures.json").read_text())[name],
            "straight": course,
            "stops": stops,
        }
    if meta["runner"]["expanded_phase"] == "wrist-heading":
        result["本轮判定"] = {p.name: assess(result["models"], p.name) for p in checkpoints}
    (output / "站立起步对照.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def assess(models, name):
    row = models[name]
    stand = row["arms"]["零速站立"]
    reference = np.array(stand["initial_actual_deg"][:2])
    deviations = {}
    for key, field in (("0.5", "half_second_actual_deg"), ("1.0", "one_second_actual_deg"),
                       ("1.5", "end_actual_deg")):
        deviations[key] = (stand[field][:2] - reference).tolist()
    parent = models["原四万轮"]
    previous = models["上轮站姿两千轮"]
    elbow = row["原口径手臂误差"]["standing_start"]["elbow_mae_deg"]
    course = row["straight"]
    limits = [x["mean_abs_cross_m"] + 0.10 for x in parent["straight"]]
    checks = {
        "站立双腕": all(abs(v) <= 8 for t in ("1.0", "1.5") for v in deviations[t]),
        "起步双肘": elbow <= previous["原口径手臂误差"]["standing_start"]["elbow_mae_deg"],
        "六档侧偏": all(x["mean_abs_cross_m"] <= limit for x, limit in zip(course, limits, strict=True)),
        "六档实速": all(abs(x["speed"] - x["gear"]) <= max(0.03, 0.05 * x["gear"]) for x in course),
        "直行与停车": all(case["survived"] for x in course for case in x["cases"]) and
                     row["stops"]["successful_stops"] == row["stops"]["total_stops"] == 48,
    }
    return {"站立腕角相对初态变化_度": deviations, "站立双腕最大绝对偏转_度": stand["peak_abs_wrist_change_deg"], "起步肘误差_度": elbow,
            "六档平均绝对侧偏_米": [x["mean_abs_cross_m"] for x in course],
            "六档实际速度_米每秒": [x["speed"] for x in course],
            "成功停车次数": row["stops"]["successful_stops"], "分项": checks, "全部满足": all(checks.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--step", type=int, help="单次评测的保存轮数")
    args = parser.parse_args()
    compare(args.run.resolve(strict=True), args.step)
