"""在按钮与自然步行验证集上比较论文训练快照。"""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from tempfile import mkdtemp

from evaluation.fs3_results import SEEDS, read, report_path
from training.fs2_capacity import read_checkpoint_metadata
from training.p4_config import ROOT, RUNS, put_json

BUTTONS = RUNS / "bones-buttons-b-20261126-v1/tuning-buttons.jsonl"
SUITES = {"tuning-buttons": 28, "tuning": 20}
PEAK_WRIST = "wrist_world_error_at_reference_peak_m"
STILL_FRACTION = "pelvis_still_fraction_on_reference_still_steps"
FINAL_PELVIS = "pelvis_horizontal_final_m"
SELECTION_METRICS = (
    (PEAK_WRIST, "walk_stop"),
    (STILL_FRACTION, "walk_stop"),
    (FINAL_PELVIS, "tuning"),
    (PEAK_WRIST, "tuning-buttons"),
)


def checkpoint_paths(run, rounds):
    checkpoints = {}
    for number in rounds:
        name = f"iter-{number - 1:06d}"
        paths = [run / part / "checkpoints" / name for part in ("formal", "continue-to-320000")]
        present = [path for path in paths if path.is_dir()]
        if len(present) != 1:
            raise ValueError(f"第 {number} 轮应有且仅有一份快照，检查路径 {paths}")
        checkpoints[number] = present[0]

    source = None
    for number, checkpoint in checkpoints.items():
        meta = read_checkpoint_metadata(checkpoint)
        if meta.get("completed_rounds") != number or not meta["config"].get("paper_training"):
            raise ValueError(f"快照的轮次或训练方式与第 {number} 轮论文设置不符，快照路径 {checkpoint}")
        configuration = (meta["config"], meta["layout"], meta["versions"])
        if source is not None and configuration != source:
            raise ValueError(f"候选快照的训练设置与其他候选不同，快照路径 {checkpoint}")
        source = configuration
    return checkpoints


def median_by_take(episodes, metric):
    by_take = defaultdict(list)
    for episode in episodes:
        value = episode[metric]
        if value is not None:
            by_take[tuple(episode["original_take_key"])].append(value)
    return median(mean(values) for values in by_take.values()) if by_take else None


def summarize(output, checkpoints):
    results = {number: {} for number in checkpoints}
    for seed in SEEDS:
        for suite, expected_count in SUITES.items():
            paths = {n: report_path(output, suite, seed, ck) for n, ck in checkpoints.items()}
            reports = {n: read(path) for n, path in paths.items()}
            reference = next(iter(reports.values()))
            identity_fields = ("clip_id", "frames", "reference_path", "ordinary_limit_control_steps")
            reference_ids = [tuple(row[k] for k in identity_fields) for row in reference["episodes"]]
            episodes = {}
            for n, report in reports.items():
                rows = report["episodes"]
                if (
                    report["seed"] != seed
                    or report["suite"] != suite
                    or Path(report["checkpoint"]) != checkpoints[n]
                    or report["physical_startup_context"] != reference["physical_startup_context"]
                    or len(rows) != expected_count
                    or len({row["clip_id"] for row in rows}) != expected_count
                    or {row["split"] for row in rows} != {"tuning_validation"}
                    or [tuple(row[k] for k in identity_fields) for row in rows] != reference_ids
                ):
                    raise ValueError(f"验证报告的片段、权重或仿真条件与预期不符，报告路径 {paths[n]}")
                episodes[n] = {row["clip_id"]: row for row in rows}

            shared = [clip[0] for clip in reference_ids
                      if all(rows[clip[0]]["complete"] for rows in episodes.values())]
            for n, rows in episodes.items():
                completed = [rows[clip] for clip in shared]
                result = {"report": str(paths[n]), "total": expected_count,
                          "complete": sum(row["complete"] for row in rows.values()),
                          "common_complete": len(shared)}
                if suite == "tuning-buttons":
                    stop = [row for row in completed if row["group"] == "walk_stop_button"]
                    result[PEAK_WRIST] = median_by_take(completed, PEAK_WRIST)
                    result["walk_stop"] = {
                        "common_complete": len(stop),
                        PEAK_WRIST: median_by_take(stop, PEAK_WRIST),
                        STILL_FRACTION: median_by_take(stop, STILL_FRACTION),
                    }
                else:
                    result[FINAL_PELVIS] = median_by_take(completed, FINAL_PELVIS)
                results[n][seed, suite] = result
    return results


def rank(results, number):
    model = results[number]
    rates = [row["complete"] / row["total"] for row in model.values()]
    scores = []
    for metric, group in SELECTION_METRICS:
        values = [model[seed, "tuning-buttons"]["walk_stop"][metric] if group == "walk_stop"
                  else model[seed, group][metric] for seed in SEEDS]
        if all(value is not None for value in values):
            scores.append(mean(values) * (1 if metric == STILL_FRACTION else -1))
        else:
            scores.append(float("-inf"))
    return (min(rates), mean(rates), *scores, -number)


def display(value, scale=100):
    return "—" if value is None else f"{value * scale:.1f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("rounds", type=int, nargs="+")
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    if not run.is_relative_to(RUNS):
        parser.error("请指定 runs 目录下的论文训练目录")
    if len(set(args.rounds)) < 2 or any(n <= 0 for n in args.rounds):
        parser.error("请提供至少两个不同的正整数轮次")
    checkpoints = checkpoint_paths(run, sorted(set(args.rounds)))
    output = Path(mkdtemp(prefix="validation-", dir=run))
    cache = output / "cache"
    cache.mkdir()
    print(f"验证输出 {output}", flush=True)
    for seed in SEEDS:
        for suite in SUITES:
            command = [sys.executable, "-B", "-u", "-m", "evaluation.fs3_evaluate",
                       str(output / f"{suite}-{seed}"), suite, str(seed), "--cache", str(cache)]
            if suite == "tuning-buttons":
                command.extend(["--button-index", str(BUTTONS)])
            subprocess.run([*command, *(str(ck) for ck in checkpoints.values())], cwd=ROOT, check=True)

    results = summarize(output, checkpoints)
    ranking = sorted(results, key=lambda n: rank(results, n), reverse=True)
    selected = checkpoints[ranking[0]]
    rule = ("先比较两种子两类验证中最低的完成率，再比较四项完成率的平均值。"
            "完成率相同时，依次比较走停峰值手腕偏差、走停停稳率、步行末帧骨盆偏差、"
            "全部按钮与拨杆的峰值手腕偏差。跟踪误差和停稳率根据所有候选共同完成的片段计算，"
            "先对同一录制的原始与镜像结果取平均，再对原始录制取中位数。指标相同时选较早轮次。")
    summary = {
        "selected": str(selected), "selected_round": ranking[0], "ranking": ranking, "rule": rule,
        "candidates": {n: {"checkpoint": str(checkpoints[n]),
                           "reports": {f"{suite}-{seed}": row for (seed, suite), row in rows.items()}}
                       for n, rows in results.items()},
    }
    put_json(output / "selection.json", summary)
    for seed in SEEDS:
        buttons = results[ranking[0]][seed, "tuning-buttons"]
        walk = results[ranking[0]][seed, "tuning"]
        print(f"种子 {seed} 共同完成片段　按钮 {buttons['common_complete']}，"
              f"走停 {buttons['walk_stop']['common_complete']}，步行 {walk['common_complete']}")
    print("轮次\t种子\t按钮完成\t步行完成\t峰值手腕(cm)\t走停峰值(cm)\t走停停稳(%)\t步行末帧(cm)")
    for n, rows in results.items():
        for seed in SEEDS:
            b, w = rows[seed, "tuning-buttons"], rows[seed, "tuning"]
            stop = b["walk_stop"]
            print(n, seed, f"{b['complete']}/{b['total']}", f"{w['complete']}/{w['total']}",
                  display(b[PEAK_WRIST]), display(stop[PEAK_WRIST]),
                  display(stop[STILL_FRACTION]), display(w[FINAL_PELVIS]), sep="\t")
    print(rule)
    print(f"入选第 {ranking[0]} 轮 {selected}")
    print(f"选择记录 {output / 'selection.json'}")


if __name__ == "__main__":
    main()
