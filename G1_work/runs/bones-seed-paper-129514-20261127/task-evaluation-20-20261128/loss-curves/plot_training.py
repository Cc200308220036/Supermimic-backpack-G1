"""Plot all logged loss terms and compare the training signal with offline tracking."""

import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np


ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent.parent / "formal-from-scratch-320000-tf32-solver30-50"
METRICS = (
    "Loss/state", "Loss/root_pos", "Loss/root_ori", "Loss/joint_pos", "Loss/joint_vel",
    "Policy/value_function", "Policy/reward", "Policy/bc_loss", "Policy/grad_norm",
)
SERIES = (
    ("Loss/state", "世界模型 · 加权状态总损失", True),
    ("Loss/root_pos", "世界模型 · 根部位置均方误差", True),
    ("Loss/root_ori", "世界模型 · 根部朝向均方误差", True),
    ("Loss/joint_pos", "世界模型 · 关节位置均方误差", True),
    ("Loss/joint_vel", "世界模型 · 关节速度均方误差", True),
    ("Policy/value_function", "价值网络 · 价值预测均方误差", True),
    ("actor_loss", "动作网络 · 优化目标（换算）", False),
    ("Policy/bc_loss", "动作网络 · 辅助模仿损失", False),
    ("Policy/grad_norm", "动作网络 · 裁剪前梯度范数", True),
)

INK = "#162b38"
MUTED = "#536875"
GRID = "#dce5ea"
BLUE = "#176d85"
ORANGE = "#bb5b31"
PURPLE = "#735985"
BAND = "#e8c78b"


def load():
    summary = json.loads((RUN / "summary.json").read_text())
    cfg = json.loads((RUN / "configuration.json").read_text())
    moves = summary["completed_rounds"]
    updates = summary["updates"]
    rounds = np.empty(updates, dtype=int)
    physical = np.empty(moves)
    learning = np.empty(updates)
    values = {key: np.empty(updates) for key in METRICS}
    i = 0
    with (RUN / "training.jsonl").open() as stream:
        for n, line in enumerate(stream):
            row = json.loads(line)
            assert row["iteration"] == n
            physical[n] = row["physical_reward_sum"] / row["env_transitions"]
            for batch in row["learning"]:
                assert batch["update"] == i + 1 and set(batch["metrics"]) == set(METRICS)
                rounds[i] = n + 1
                learning[i] = row["learning_rate"]
                for key in values:
                    values[key][i] = batch["metrics"][key]
                i += 1
    assert n + 1 == moves and i == updates and np.all(np.isfinite(physical))
    assert all(np.all(np.isfinite(value)) for value in values.values())
    assert np.all(values["Policy/bc_loss"] == 0.0)
    dt = cfg["layout"]["policy_dt_s"]
    values["actor_loss"] = -values["Policy/reward"] * cfg["runner"]["policy"]["horizon"] * dt
    ceiling = dt * sum(r["weight"] for r in cfg["env"]["rewards"].values() if r["weight"] > 0)
    return rounds, physical / ceiling, learning, values


def statistics(rounds, values, window):
    groups = np.arange(0, 320_001, window)
    cuts = np.searchsorted(rounds, groups, side="right")
    partitions = [values[i:j] for i, j in zip(cuts[:-1], cuts[1:], strict=True)]
    assert all(block.size for block in partitions)
    means = np.array([block.mean() for block in partitions])
    lower = np.array([block.min() for block in partitions])
    upper = np.array([block.max() for block in partitions])
    return (groups[:-1] + window / 2) / 1000, means, lower, upper


def style():
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font_manager.fontManager.addfont(font_path)
    plt.rcParams.update({
        "font.family": font_manager.FontProperties(fname=font_path).get_name(),
        "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
        "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": GRID, "axes.facecolor": "white", "figure.facecolor": "white",
        "axes.unicode_minus": False, "legend.frameon": False, "savefig.facecolor": "white",
    })


def decorate(ax, title, start=0):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlim(start, 320)
    ax.xaxis.set_major_locator(MultipleLocator(40))
    ax.axvspan(96, 128, alpha=0.21, color=BAND, lw=0, zorder=0)
    ax.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.8)
    ax.tick_params(axis="both", length=0, pad=5, labelsize=9)


def full_curves(rounds, values):
    fig, axes = plt.subplots(3, 3, figsize=(15.2, 10.0), sharex=True)
    fig.subplots_adjust(left=0.081, right=0.969, top=0.850, bottom=0.106, hspace=0.44, wspace=0.27)
    fig.text(0.078, 0.946, "SuperMimic 背包 G1 · 32 万轮训练损失", size=25, weight="bold")
    fig.text(0.080, 0.904, "深线为每 1,000 轮均值，浅色覆盖每 250 轮内的最小值到最大值。"
             "金色区域标出固定动作评测明显下降的区间。", size=11, color=MUTED)
    for ax, (key, title, logarithmic) in zip(axes.flat, SERIES, strict=True):
        decorate(ax, title)
        x, _, low, high = statistics(rounds, values[key], 250)
        smoothed_x, mean, _, _ = statistics(rounds, values[key], 1000)
        color = BLUE if key.startswith("Loss/") else ORANGE if key == "Policy/value_function" else PURPLE
        if logarithmic:
            ax.set_yscale("log")
        if key == "Policy/bc_loss":
            ax.set_yticks([0])
            ax.set_ylim(-0.0005, 0.0005)
        ax.fill_between(x, low, high, color=color, alpha=0.20, lw=0)
        ax.plot(smoothed_x, mean, color=color, lw=1.75)
    for ax in axes[-1]:
        ax.set_xlabel("训练轮次（千轮）", labelpad=7)
    fig.text(0.081, 0.032, "动作网络优化目标 = −记录中的想象回报 × 32 步 × 0.02 秒。"
             "本次辅助模仿损失始终为 0。梯度范数用于观察更新幅度。", size=10, color=MUTED)
    fig.savefig(ROOT / "full-loss-curves.png", dpi=170)
    plt.close(fig)


def load_sampling():
    from wandb.proto.wandb_internal_pb2 import Record
    from wandb.sdk.internal.datastore import DataStore

    file, = (RUN / "wandb").glob("offline-run-*/run-*.wandb")
    store = DataStore()
    store.open_for_scan(str(file))
    prefix = "Metrics/motion/"
    observations = []
    while (raw := store.scan_data()) is not None:
        record = Record.FromString(raw)
        if record.WhichOneof("record_type") != "history":
            continue
        row = {item.key or "/".join(item.nested_key): json.loads(item.value_json)
               for item in record.history.item}
        observations.append({
            "round": row["_step"] + 1,
            "top_bin_probability": row[prefix + "sampling_top1_prob"],
            "normalized_entropy": row[prefix + "sampling_entropy"],
            "top_bin_fraction": row[prefix + "sampling_top1_bin"],
        })
    loader = json.loads((RUN / "loader.json").read_text())
    assert len(observations) == 2501 and observations[-1]["round"] == 320_000
    details = {"bin_count": (loader["frames"] + 49) // 50, "bin_seconds": 1.0, "history": observations}
    (ROOT / "sampling-history.json").write_text(json.dumps(details, allow_nan=False) + "\n")
    return observations


def compare(rounds, physical, learning):
    with (ROOT.parent / "ranking.csv").open() as stream:
        scores = sorted(csv.DictReader(stream), key=lambda row: int(row["round"]))
    x = np.array([int(row["round"]) for row in scores]) / 1000
    assert len(x) == 20 and np.array_equal(x, np.arange(16, 321, 16))
    fig, axes = plt.subplots(3, 2, figsize=(14.5, 10.5), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.965, top=0.824, bottom=0.108, hspace=0.49, wspace=0.26)
    fig.text(0.083, 0.929, "训练内奖励与固定动作评测的走势", size=24, weight="bold")
    fig.text(0.085, 0.881, "背包 G1 · 同一批 48 段参考动作，20 份权重每隔 16,000 轮取一次。", size=11, color=MUTED)
    ax = axes[0, 0]
    decorate(ax, "固定动作 · 归一化回报")
    for key, name, color in [
        ("walk_return", "步行", "#2a7693"), ("run_return", "慢跑", "#40815d"),
        ("shift_return", "换重心", "#ad6137"), ("button_return", "按键动作", PURPLE),
        ("tracking_return", "四组等权平均", INK),
    ]:
        ax.plot(x, [float(row[key]) for row in scores], label=name, color=color,
                marker="o", ms=3.4, lw=2.8 if key == "tracking_return" else 1.35)
    ax.set_ylim(0.815, 1.006)
    ax.legend(loc="lower left", ncol=2, fontsize=8.2, labelspacing=0.28, handlelength=1.15)
    ax = axes[0, 1]
    decorate(ax, "带行程的仿真按钮 · 按下并释放")
    success = np.array([int(row["button_success"].split("/")[0]) for row in scores])
    ax.bar(x, success, width=9, color=BLUE, alpha=0.87)
    ax.set(ylim=(0, 8.3), yticks=[0, 2, 4, 6, 8])
    i = int(success.argmax())
    ax.annotate(f"{int(x[i])} 千轮 · {success[i]}/8", (x[i], success[i]), xytext=(9, 9),
                textcoords="offset points", color=BLUE, fontsize=10)
    ax = axes[1, 0]
    decorate(ax, "训练采集 · 归一化单步奖励（1.6 万轮起）", start=16)
    t, mean, _, _ = statistics(np.arange(1, physical.size + 1), physical, 1000)
    ax.plot(t[t >= 16], mean[t >= 16], lw=1.8, color=BLUE)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_ylim(0.855, 0.934)
    ax = axes[1, 1]
    decorate(ax, "学习率 · 25 万轮后保持 0.000006")
    t, mean, _, _ = statistics(rounds, learning, 1000)
    ax.plot(t, mean * 1e4, lw=1.8, color=PURPLE)
    ax.set_ylabel("学习率 × 10,000", labelpad=7)
    ax.axvline(250, color=MUTED, linestyle="--", alpha=0.6, lw=1)
    samples = load_sampling()
    sample_rounds = np.array([row["round"] for row in samples])
    ax = axes[2, 0]
    decorate(ax, "训练重置 · 最集中区间的抽样概率")
    probability = np.array([row["top_bin_probability"] for row in samples])
    ax.plot(sample_rounds / 1000, 100 * probability, color=ORANGE, lw=0.7, alpha=0.37)
    t, mean, _, _ = statistics(sample_rounds, probability, 4000)
    ax.plot(t, 100 * mean, color=ORANGE, lw=1.7)
    ax.set_ylabel("单个一秒区间的最高概率（%）", labelpad=8)
    early = np.flatnonzero((sample_rounds >= 88_000) & (sample_rounds <= 104_000))
    index = early[probability[early].argmax()]
    ax.annotate(f"{sample_rounds[index]:,} 轮 · {probability[index]:.1%}",
                (sample_rounds[index] / 1000, 100 * probability[index]),
                xytext=(8, 3), textcoords="offset points", color=ORANGE, size=8.8)
    ax.set_ylim(0, 45)
    ax = axes[2, 1]
    decorate(ax, "训练重置 · 抽样分布的归一化熵")
    entropy = np.array([row["normalized_entropy"] for row in samples])
    ax.plot(sample_rounds / 1000, entropy, color=PURPLE, lw=0.7, alpha=0.34)
    t, mean, _, _ = statistics(sample_rounds, entropy, 4000)
    ax.plot(t, mean, color=PURPLE, lw=1.7)
    ax.set_ylim(0.57, 1.029)
    axes[0, 0].set_xlim(0, 326)
    for ax in axes[-1]:
        ax.set_xlabel("训练轮次（千轮）", labelpad=7)
    fig.text(0.083, 0.033, "采集奖励按单步上限 0.10 归一化，固定评测按完整动作的最大奖励归一化。"
             "抽样图的深线为每 4,000 轮的记录均值。", size=10, color=MUTED)
    fig.savefig(ROOT / "training-vs-evaluation.png", dpi=170)
    plt.close(fig)


def save_data(rounds, physical, learning, values):
    with gzip.open(ROOT / "loss-series.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("round", "update", "learning_rate", *values))
        writer.writerows(zip(rounds, range(1, len(rounds) + 1), learning, *values.values(), strict=True))
    fields = (*METRICS, "actor_loss")
    checkpoints = {}
    for end in (32_000, 80_000, 96_000, 112_000, 128_000, 160_000, 240_000, 320_000):
        active = (rounds > end - 4000) & (rounds <= end)
        checkpoints[end] = {
            "first_round": end - 3999, "last_round": end,
            "mean_training_step_reward_normalized": float(physical[end - 4000:end].mean()),
            "mean_learning_rate": float(learning[active].mean()),
            **{k: float(values[k][active].mean()) for k in fields},
        }
    data = {
        "training_rounds": len(physical), "logged_updates": len(rounds),
        "first_update_round": int(rounds[0]), "last_update_round": int(rounds[-1]),
        "metrics": list(values), "checkpoint_windows": checkpoints,
    }
    (ROOT / "training-window-means.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    rounds, physical, learning, values = load()
    style()
    full_curves(rounds, values)
    compare(rounds, physical, learning)
    save_data(rounds, physical, learning, values)
