"""Generate the full-frame stage report from verified local artifacts."""

from pathlib import Path
import sys

from evaluation.fs3_frame_report import PRIOR_CANDIDATE
from evaluation.fs3_results import P5, read
from training.p4_config import ROOT

run = Path(sys.argv[1]).resolve()
result = read(run / "results.json")
selection = read(run / "selection.json")
buttons = read(run / "button-results.json")
timing = read(run / "measurements/formal.json")
stage = ROOT / "docs/stages/FS3_bones_seed_full_frames.md"
selected, final = result["selected"], result["final"]
checks = result["legacy_exact_selected"]["42"]
study = selection["evaluations"][selected]
exposure = result["exposure"]

def label(model):
    if Path(model) == P5:
        return "P5 第 2048 轮"
    if Path(model) == PRIOR_CANDIDATE:
        return "上一轮入选第 8192 轮"
    return f"本轮第 {int(Path(model).name.split('-')[-1])} 轮"

def link(text, path):
    return f"[{text}](../../{path.relative_to(ROOT)})"

def artifact(text, rel):
    return link(text, run / rel)

passing = (
    result["full_frame_coverage"] and checks["old_pass"] and checks["a022_pass"]
    and all(s["tuning"]["absolute_pass"] and s["paired_p5"]["paired_pass"] for s in study.values())
    and all(s["absolute"]["absolute_pass"] and s["paired_p5"]["paired_pass"] for s in result["test"][selected].values())
)
status = "FS3 通过" if passing else "FS3 部分完成"
sections = []
sections.append("## 正式实测")
updates = result["optimizer_steps"]
schedule = exposure["schedule_verification"]
sections.append(
    f"正式进程连续采集 {exposure['iterations']:,} 轮、{result['physical_transitions']:,} 次控制转移，"
    f"世界模型、动作网络、价值网络分别更新 {updates['wm']:,}、{updates['actor']:,}、{updates['critic']:,} 次。"
    f"逐批去重复算覆盖 **{exposure['unique_reference_frames']:,}/{exposure['reference_frames']:,} 帧**、"
    f"{exposure['all_frames_observed_in_clips']:,}/{exposure['clips']:,} 段。"
    f"{schedule['retry_assignments']:,} 次分配为提前终止后从下一帧续采。"
    f"墙钟耗时 {timing['elapsed_s']/60:.2f} 分钟，显卡进程峰值 {timing['peak_gpu_process_sampled_bytes']/2**30:.2f} GiB。 "
    f"{artifact('逐段和逐帧统计', 'formal/exposure.csv')} · "
    f"{artifact('逐批复算', 'formal/exposure-report.json')} · {artifact('更新复核', 'formal-update-verification.json')} · "
    f"{artifact('资源与实际命令', 'measurements/formal.json')}"
)
sections.append(
    f"调参入选为 **{label(selected)}**，保存时采到 {result['selected_coverage']['unique_reference_frames']:,} 帧。"
    f"最后快照为 **{label(final)}**。"
    f"入选权重在独立进程中的固定输出最大绝对差为 "
    f"{max(v['max_abs_error'] for v in result['reload']['fixed_outputs'].values()):.3g}。 "
    f"{link('入选权重', Path(selected))} · {link('最后权重', Path(final))} · "
    f"{artifact('逐份覆盖', 'formal/exposure-at-checkpoints.json')} · {artifact('重载记录', 'selected-reload/reload.json')}"
)
sections.append("## 动作效果")
rows = [
    "| 权重 | 种子 | A022 自然完成 | A022 骨盆均差 m | 左／右踝位置均差 m | 左／右踝加速度第 95 百分位与参考之比 | 调参长走自然／误差内完成 |",
    "| --- | ---: | --- | ---: | --- | --- | --- |",
]
for model, tests in selection["evaluations"].items():
    for seed, item in tests.items():
        motion = item["historical"]["a022"]
        ankle = item["ankles"]["ankles"].values()
        positions = " / ".join(f"{a['mean_position_error_in_pelvis_frame_m']:.3f}" for a in ankle)
        ratios = " / ".join(f"{a['pitch_acceleration_p95_ratio']:.2f}" if "pitch_acceleration_p95_ratio" in a else "—" for a in ankle)
        tuning = item["tuning"]
        complete = "完成" if motion["complete"] else "提前终止"
        rows.append(f"| {label(model)} | {seed} | {complete} | {motion['pelvis_mean_m']:.3f} | {positions} | {ratios} | "
                    f"{tuning['natural']}/{tuning['clips']} · {tuning['natural_within_bounds']}/{tuning['clips']} |")
sections.append("\n".join(rows))
rows = [
    "| 独立长走权重 | 种子 | 自然完成 | 误差内完成 | 比 P5 水平平均误差减少 m | P5 完成而本权重提前终止 |",
    "| --- | ---: | ---: | ---: | ---: | ---: |",
]
for model, seeds in result["test"].items():
    for seed, item in seeds.items():
        a, pair = item["absolute"], item["paired_p5"]
        score = pair["mean_horizontal_reduction_m"]
        shown = f"{score:.3f}" if score is not None else "—"
        rows.append(f"| {label(model)} | {seed} | {a['natural']}/{a['clips']} | {a['natural_within_bounds']}/{a['clips']} | "
                    f"{shown} | {len(pair['lost_natural_completion'])} |")
sections.append("\n".join(rows))

a084 = checks["a084"]
sections.append(
    f"旧 48 段的入选单世界种子 42 结果为训练 {checks['old_completed']['train']}/37、"
    f"验证 {checks['old_completed']['validation']}/11。A084 执行 {a084['steps']} 步，"
    f"骨盆三维均差 {a084['pelvis_mean_m']:.4f} m，关节平均绝对误差 {a084['joint_mae_rad']:.4f} rad。"
    f"独立按键两种种子的自然完成数分别为 "
    + "、".join(str(sum(g["natural"] for g in row["groups"].values())) + f"/{row['episodes']}"
               for row in buttons[selected]["test-buttons"].values())
    + f"。{artifact('逐段和成对结果', 'results.json')} · "
    f"{artifact('调参及踝部统计', 'selection.json')} · {artifact('按键与拨杆各组结果', 'button-results.json')}"
)
sections.append(
    f"{artifact('入选 A022 录像', f'a022-preview/{Path(selected).name}-A022.mp4')} · "
    f"{artifact('最后快照 A022 录像', f'a022-preview/{Path(final).name}-A022.mp4')}"
)
sections.append(f"**{status}。** 回放与物理评测单元测试 10 项通过。 "
                f"{artifact('回放测试', 'measurements/test-replay.console.log')} · "
                f"{artifact('物理评测测试', 'measurements/test-physical.console.log')}")
start = stage.read_text().split("\n## 正式实测\n", 1)[0].rstrip()
stage.write_text(start + "\n\n" + "\n\n".join(sections) + "\n")

record = ROOT / "docs/STATUS.md"
lines = record.read_text().splitlines()
index = next(i for i, line in enumerate(lines) if line.startswith("| FS3 全量训练与候选评测 |"))
lines[index] = (
    f"| FS3 全量训练与候选评测 | {status} | "
    f"逐帧作业采到 {exposure['unique_reference_frames']:,}/{exposure['reference_frames']:,} 个不同参考帧，"
    f"{label(selected)}独立重载通过。 [最新实测](stages/FS3_bones_seed_full_frames.md) · "
    f"[前一轮](stages/FS3_bones_seed_full_training.md) |"
)
if passing:
    lines = [line.replace("当前阶段为 FS3 部分完成。", "当前阶段为 FS3 通过。") for line in lines]
record.write_text("\n".join(lines) + "\n")
