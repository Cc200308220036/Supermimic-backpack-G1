"""核对两组权重、采样数，汇总全部保存点的慢走与组合指令评测。"""

import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "evaluation"
CFG = json.loads((ROOT.parent / "training-design.json").read_text())
PARENT = Path(CFG["initialize_from"])


def average(rows, key):
    return np.mean([r[key] for r in rows], axis=0)


def read(label):
    data = json.loads((OUT / (label + ".json")).read_text())
    grid = json.loads((OUT / (label + "-grid.json")).read_text())
    slow = [r for r in data["routes"] if r["gear"] == 0.15]
    entries = []
    for name in ("起步", "降速"):
        rows = [r for r in slow if r["entry"] == name]
        entries.append(
            dict(
                speed=average(rows, "speed"),
                lateral=average(rows, "lateral_m"),
                yaw=average(rows, "yaw_deg"),
                excess=average(rows, "excess_deg").tolist(),
                palm=average(rows, "palm_mean_deg").tolist(),
                elbow=average(rows, "elbow_deg").tolist(),
                stood=average(rows, "standing_deg").tolist(),
                walked=sum(r["survived"] and min(r["steps"]) >= 2 for r in rows),
            )
        )
    combo = [
        j
        for j, (v, w) in enumerate(
            (v, w) for v in range(15) for w in range(15) if (v, w) != (7, 7)
        )
        if v != 7 and w != 7
    ]
    side = grid["commands"][448:]
    assert len(side) == 224 and len(combo) == 196
    return dict(
        entries=entries,
        stopped=data["stops"]["successful_stops"],
        total_stops=data["stops"]["total_stops"],
        grid_falls=grid["fell_trials"],
        compound_falls=sum(side[i]["failed_trials"] for i in combo),
        heading_at_two=average(
            [r for r in data["routes"] if r["gear"] == 2], "yaw_deg"
        ),
        lateral_at_two=average(
            [r for r in data["routes"] if r["gear"] == 2], "lateral_m"
        ),
        speed_at_two=average([r for r in data["routes"] if r["gear"] == 2], "speed"),
        grid_error=grid["median_relative_error"],
    )


def main():
    torch.set_num_threads(1)
    labels = [
        "parent",
        *[
            f"{group}-step-{step:06d}"
            for group in ("weight-0", "weight-005")
            for step in (500, 1000, 1500, 2000)
        ],
    ]
    results = {label: read(label) for label in labels}
    configs = []
    base = torch.load(PARENT / "actor.pt", map_location="cpu", weights_only=True)
    for group, weight in (("weight-0", 0.0), ("weight-005", 0.05)):
        (root,) = (ROOT / group).glob("logs/*/*/checkpoints")
        saved = sorted(root.glob("step-*"))
        assert [p.name for p in saved] == [
            f"step-{n:06d}" for n in (500, 1000, 1500, 2000)
        ]
        for p in saved:
            meta = json.loads((p / "metadata.json").read_text())
            assert (
                meta["initial_step"] == 195000
                and Path(meta["initialize_from"]) == PARENT
            )
            assert meta["continuation_steps"] == int(p.name[5:])
            assert (
                meta["runner"]["palm_weight"] == weight
                and meta["runner"]["velocity_encoder_only"]
            )
            actor = torch.load(p / "actor.pt", map_location="cpu", weights_only=True)
            changed = [k for k in actor if not torch.equal(actor[k], base[k])]
            assert any(k.startswith("encoders.velocity.") for k in changed) and all(
                k.startswith(("encoders.velocity.", "goal_normalizers.velocity."))
                for k in changed
            )
            assert all(torch.isfinite(v).all() for v in actor.values())
            assert (p / "policy_velocity.onnx").is_file()
        results[group + "-sampling"] = meta["slow_cruise_counts_exact_adjacent"]
        configs.append(
            {
                k: v
                for k, v in meta["runner"].items()
                if k not in ("palm_weight", "run_name")
            }
        )
    assert configs[0] == configs[1]
    (OUT / "汇总.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    lines = [
        "# 0.15 米/秒直行与掌向奖励对比",
        "",
        "两组从混合导航第 4 万轮权重分别接续 2,000 轮，累计各 197,000 轮。随机种子 42，使用同一指令表。每 500 轮保存。已逐张量比较，控制网络中仅速度编码器与速度输入归一化统计发生变化。数据均来自背包 G1 平地仿真。",
        "",
        "## 慢走",
        "",
        "掌向越界角取左右手相对各自步相容许范围的正超出量，再对四个朝向和恒速末 12 秒取平均。交替迈步看末 10 秒，双脚依次落地且同一脚前移至少 2 厘米，两脚各两次计为通过。",
        "",
        "| 系数与轮数 | 来路 | 实速（米/秒） | 侧偏（米） | 净航向变化（度） | 左 / 右掌越界（度） | 左 / 右肘弯曲（度） | 交替迈步 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    def desc(label):
        if label == "parent":
            return "原权重"
        return (
            ("0.05" if label.startswith("weight-005") else "0")
            + " · "
            + str(int(label.split("-")[-1]))
        )

    for label in labels:
        for entry, r in zip(("起步", "降速"), results[label]["entries"]):
            e = r["excess"]
            b = r["elbow"]
            lines.append(
                f"| {desc(label)} | {entry} | {r['speed']:.3f} | {r['lateral']:.2f} | {r['yaw']:.1f} | {e[0]:.2f} / {e[1]:.2f} | {b[0]:.1f} / {b[1]:.1f} | {r['walked']}/4 |"
            )
    lines += [
        "",
        "## 高速、停车和转向",
        "",
        "侧移叠加转向取侧速与角速度均非零的 196 项指令，各测四个朝向。六档停车每档四个朝向，每个朝向两次。",
        "",
        "| 系数与轮数 | 2 米/秒实速 | 2 米/秒侧偏（米） | 停稳 | 侧移加转向跌倒 | 全部指令跌倒 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label in labels:
        r = results[label]
        lines.append(
            f"| {desc(label)} | {r['speed_at_two']:.3f} | {r['lateral_at_two']:.2f} | {r['stopped']}/48 | {r['compound_falls']}/784 | {r['grid_falls']}/2688 |"
        )
    lines += [
        "",
        "两种来路的每个精确 0.15 平台包含 750 个控制步。下表是物理采集中实际给出的恒速控制步，顺序为精确 0.15 / 邻近速度。",
        "",
        "| 系数 | 站姿起步 | 行走降速 |",
        "|---|---:|---:|",
    ]
    for group, w in (("weight-0", "0"), ("weight-005", "0.05")):
        a, b = results[group + "-sampling"]
        lines.append(f"| {w} | {a[0]:,} / {a[1]:,} | {b[0]:,} / {b[1]:,} |")
    lines += [
        "",
        "[逐项汇总](汇总.json) · [掌向参考](../reference.json) · [逐项评测实现](../evaluate.py)",
    ]
    (OUT / "训练对比.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
