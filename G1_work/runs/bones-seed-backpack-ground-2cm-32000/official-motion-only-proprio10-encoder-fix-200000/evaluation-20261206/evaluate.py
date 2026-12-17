"""复用上一轮仿真流程，评测本次保存的全部动作权重。"""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import mean


OUTPUT = Path(__file__).resolve().parent
RUN = OUTPUT.parent
PREVIOUS = RUN.parent / "official-motion-only-proprio10-150000"
SPEC = spec_from_file_location("previous_evaluation", PREVIOUS / "evaluate_checkpoints.py")
evaluation = module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


def models():
    checkpoints = RUN / "checkpoints"
    retained = {}
    for folder in sorted(checkpoints.glob("round-*")):
        metadata = evaluation.read(folder / "metadata.json")
        step = metadata["step"]
        completed = metadata["completed_rounds"]
        actor = folder / "actor.pt"
        original = checkpoints / f"iter-{step:06d}" / "actor.pt"
        if completed != step + 1 or folder.name != f"round-{completed:06d}" or not actor.samefile(original):
            raise ValueError(f"轮次与权重文件不一致 {folder}")
        retained[completed] = (actor, metadata["runner"])
    common_runner = retained[200000][1]
    points = []
    for actor in sorted(checkpoints.glob("iter-*/actor.pt")):
        completed = int(actor.parent.name.removeprefix("iter-")) + 1
        weights, runner = retained.get(completed, (actor, common_runner))
        points.append((f"round-{completed:06d}", weights, runner))
    if len(points) != 52 or points[-1][0] != "round-200000":
        raise ValueError("权重清单与本次保存记录不一致")
    return points


def merge_shards(mode, shards):
    rows = {}
    for index in range(shards):
        part = evaluation.read(OUTPUT / f"{mode}-{index}" / f"{mode}.json")
        if rows.keys() & part.keys():
            raise ValueError(f"同组权重重复出现 {mode}")
        rows.update(part)
    return rows


def tracking_rank(row):
    return (
        row["minimum_group_completion"], row["average_group_completion"],
        row["tracking_return"], -row["round"],
    )


def summarize(points, shards):
    tracking = merge_shards("tracking", shards)
    buttons = merge_shards("buttons", shards)
    offsets = merge_shards("buttons-offsets", shards)
    expected = {name for name, _, _ in points}
    if any(set(results) != expected for results in (tracking, buttons, offsets)):
        raise ValueError("评测结果缺少权重")

    rows = []
    for name, weights, _ in points:
        track, front, side = tracking[name], buttons[name], offsets[name]
        cases = front["cases"] + side["cases"]
        if len(front["cases"]) != 5 or len(side["cases"]) != 6 or len(track["cases"]) != 48:
            raise ValueError(f"场景数量有误 {name}")
        if any(item["actor"] != str(weights) for item in (track, front, side)):
            raise ValueError(f"评测权重与清单不一致 {name}")
        rates = [row["completed"] / row["total"] for row in track["groups"].values()]
        success = [row for row in cases if row["success"]]
        rows.append(dict(
            round=int(name.removeprefix("round-")), actor=str(weights),
            front_success=sum(row["success"] for row in front["cases"]),
            offset_success=sum(row["success"] for row in side["cases"]),
            button_success=len(success),
            mean_trigger_s=mean(row["trigger_s"] for row in success) if success else None,
            tracking_complete=track["completed"], minimum_group_completion=min(rates),
            average_group_completion=mean(rates), tracking_return=track["return"],
        ))
    ranked = sorted(rows, key=lambda row: (row["button_success"], *tracking_rank(row)), reverse=True)
    best_tracking = max(rows, key=tracking_rank)
    rechecks = {}
    for path in sorted(OUTPUT.glob("trial-*/tracking.json")):
        name = f"round-{int(path.parent.name.removeprefix('trial-')):06d}"
        result = evaluation.read(path)[name]
        if name not in tracking or result["actor"] != tracking[name]["actor"]:
            raise ValueError(f"复测权重与清单不一致 {path}")
        rechecks[name] = result
    ranking = {
        "best_overall": ranked[0], "best_tracking": best_tracking, "ranking": ranked,
        "tracking": tracking, "buttons": buttons, "offsets": offsets, "tracking_rechecks": rechecks,
    }
    evaluation.write(OUTPUT / "results.json", ranking)

    best = ranked[0]
    lines = [
        "# 20 万轮纯动作训练权重评测",
        "",
        f"按键优先选第 {best['round']:,} 轮，完成 {best['button_success']}/11 个场景，"
        f"动作跟踪四类等权回报为 {best['tracking_return']:.5f}。",
        f"参考动作跟踪优先选第 {best_tracking['round']:,} 轮，"
        f"四类等权回报为 {best_tracking['tracking_return']:.5f}。",
        "",
        "52 组权重均在同样的场景各评测一次。五份指定轮次保存文件与各自的原始权重共用同一文件。",
        "每组评测 48 段参考动作，包括走路 12 段、跑步 12 段、重心转移 8 段、按键示范 16 段。"
        "这 48 段动作的原始录制均包含在本次训练数据中。",
        "视觉按键包括高、中、低三个键，两个起始距离，以及三种高度各向左、右偏移 15 厘米。",
        "按下、回弹、右手离开和末尾站稳均满足时，记为完成。",
        "",
        "排名先比较按键完成数。同分时，依次比较参考动作四类中最低的完成率、四类平均完成率、"
        "四类等权回报。同分取较早轮次。",
        "",
        "| 排名 | 轮次 | 正中与近远按键 | 横移按键 | 动作完成 | 四类等权回报 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for place, row in enumerate(ranked, 1):
        lines.append(
            f"| {place} | {row['round']:,} | {row['front_success']}/5 | {row['offset_success']}/6 | "
            f"{row['tracking_complete']}/48 | {row['tracking_return']:.5f} |"
        )
    if rechecks:
        lines.extend([
            "", "## 独立跟踪复测", "",
            "| 轮次 | 动作完成 | 批量回报 | 复测回报 |",
            "|---:|---:|---:|---:|",
        ])
        for name, row in rechecks.items():
            completed = int(name.removeprefix("round-"))
            lines.append(
                f"| {completed:,} | {row['completed']}/48 | "
                f"{tracking[name]['return']:.5f} | {row['return']:.5f} |"
            )
    (OUTPUT / "权重评测.md").write_text("\n".join(lines) + "\n")
    print(f"按键优先 第 {best['round']} 轮，{best['button_success']}/11", flush=True)
    print(f"动作跟踪 第 {best_tracking['round']} 轮，回报 {best_tracking['tracking_return']:.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("tracking", "buttons", "buttons-offsets", "summary"))
    parser.add_argument("--shards", default=1, type=int)
    parser.add_argument("--index", default=0, type=int)
    parser.add_argument("--round", type=int, help="使用指定轮次试跑")
    args = parser.parse_args()
    if not 0 <= args.index < args.shards:
        parser.error("分组编号超出范围")

    points = models()
    if args.mode == "summary":
        summarize(points, args.shards)
        return

    import torch

    torch.set_num_threads(1)
    if args.round is not None:
        points = [point for point in points if point[0] == f"round-{args.round:06d}"]
        if not points:
            parser.error("指定轮次的权重不存在")
        output = OUTPUT / f"trial-{args.round}"
    else:
        points = points[args.index::args.shards]
        output = OUTPUT / f"{args.mode}-{args.index}"
    output.mkdir(exist_ok=True)
    if args.mode == "tracking":
        evaluation.tracking_tests(points, output)
    else:
        evaluation.button_tests(points, output, offsets=args.mode == "buttons-offsets")


if __name__ == "__main__":
    main()
