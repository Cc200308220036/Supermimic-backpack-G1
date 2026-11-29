"""Rank P5 snapshots by physical evaluation and plot local learning curves."""

import argparse
import json
import os
import re
from pathlib import Path
from statistics import mean, median

from training.p4_config import RUNS, put_json


def physical_rank(report):
    pilot = report["pilot"]
    if "validation" not in report["splits"]:
        return (int(report["pilot_pass"]), int(pilot["complete"]), pilot["steps"],
                -pilot["pelvis_mean_m"], -pilot["joint_mae_rad"])
    validation = [row for row in report["episodes"] if row["split"] == "validation"]
    completed = [row for row in validation if row["complete"]]
    return (
        int(report["p5_pass"]), report["splits"]["validation"]["complete"],
        report["splits"]["train"]["complete"], int(report["pilot_pass"]),
        mean(r["steps"] / r["frames"] for r in validation),
        -mean(r["pelvis_mean_m"] for r in (completed or validation)),
    )


def build_report(run):
    os.environ.setdefault("MPLCONFIGDIR", str(run / "plot-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from matplotlib import font_manager

    cjk_font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if cjk_font.exists():
        font_manager.fontManager.addfont(cjk_font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=cjk_font).get_name()

    updates = []
    transitions = 0
    with (run / "training.jsonl").open() as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith("\n"):
                    break
                raise
            transitions += row["env_transitions"]
            updates.extend((transitions, item["metrics"]) for item in row["learning"])
    candidates = {"pilot": [], "full": []}
    for path in sorted(run.glob("evaluation-p5-iter-*/report.json")):
        match = re.fullmatch(r"evaluation-p5-iter-(\d+)-(pilot|full)", path.parent.name)
        if match is None:
            continue
        iteration, scope = int(match[1]), match[2]
        result = json.loads(path.read_text())
        reloaded = json.loads(path.with_name("reload.json").read_text())
        assert iteration == reloaded["iteration"]
        candidates[scope].append({
            "iteration": iteration, "report": str(path), "result": result,
            "checkpoint": reloaded["checkpoint"], "updates": reloaded["updates"],
        })
    ranking = {}
    for scope, results in candidates.items():
        ranked = sorted(results, key=lambda r: (*physical_rank(r["result"]), -r["iteration"]), reverse=True)
        ranking[scope] = [{
            "checkpoint": r["checkpoint"], "iteration": r["iteration"], "report": r["report"],
            "rank_values": physical_rank(r["result"]), "pilot_pass": r["result"]["pilot_pass"],
            "p5_pass": r["result"]["p5_pass"], "completion": r["result"]["splits"],
        } for r in ranked]
    put_json(run / "selection.json", ranking)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    stride = max(1, len(updates) // 250)
    bins = [updates[i:i + stride] for i in range(0, len(updates), stride)]
    xs = [chunk[-1][0] for chunk in bins]
    for ax, key, title in ((axes[0, 0], "Loss/state", "世界模型监督损失"),
                           (axes[0, 1], "Policy/reward", "想象回报")):
        ax.plot(xs, [median(m[key] for _, m in chunk) for chunk in bins])
        ax.set(title=title, xlabel="物理环境转换数")
    ax = axes[1, 0]
    pilot_rows = candidates["pilot"] or candidates["full"]
    if pilot_rows:
        ax.plot([r["iteration"] for r in pilot_rows], [r["result"]["pilot"]["steps"] for r in pilot_rows],
                "-o", label="实际执行步数")
        ax.axhline(pilot_rows[0]["result"]["pilot"]["frames"], linestyle="--", color=".5", label="参考帧数")
        ax.legend()
    ax.set(title="首段物理回放", xlabel="训练轮次", ylabel="步数")
    ax = axes[1, 1]
    if candidates["full"]:
        for k in ("train", "validation"):
            items = [r["result"]["splits"][k] for r in candidates["full"]]
            ax.plot([r["iteration"] for r in candidates["full"]],
                    [v["complete"] / v["episodes"] for v in items], "-o", label={"train": "训练", "validation": "验证"}[k])
        ax.set(title="物理完成比例", xlabel="训练轮次", ylabel="完成比例", ylim=(0, 1.05))
        ax.legend()
    elif pilot_rows:
        ax.plot([r["iteration"] for r in pilot_rows],
                [r["result"]["pilot"]["pelvis_mean_m"] for r in pilot_rows], "-o")
        ax.axhline(0.20, linestyle="--", color=".5", label="评测要求")
        ax.set(title="首段骨盆位置误差", xlabel="训练轮次", ylabel="平均误差（m）")
        ax.legend()
    else:
        ax.axis("off")
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.savefig(run / "training-curves.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    if run.parent != RUNS:
        parser.error("Expected a local run inside runs")
    build_report(run)


if __name__ == "__main__":
    main()
