"""比较两种渐进前推方式的跟踪偏差和接触力。"""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
runs = []
for folder, label, color in [
    (root.parent / "渐进放开0点9秒", "只渐进放开", "#966546"),
    (root, "渐进放开并持续对准", "#087c71"),
]:
    summary = json.loads((folder / "summary.json").read_text())
    trace = np.load(folder / "执行记录.npz")
    t = trace["tick"] * summary["dt_s"] - summary["forward_start_s"]
    runs.append((trace, t, label, color))

mpl.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 11,
                     "axes.unicode_minus": False, "axes.spines.right": False,
                     "axes.spines.top": False, "axes.edgecolor": "#a6afb7"})
fig, axes = plt.subplots(3, 1, figsize=(11.9, 8.2), sharex=True)
fig.subplots_adjust(top=.82, bottom=.115, left=.112, right=.964, hspace=.37)
fig.text(.05, .947, "前推期间持续对准｜指尖偏差和接触力", size=20, weight="bold", color="#173045")
fig.text(.05, .898, "两次仿真均用 0.9 秒渐进放开和训练用软 PD。时间零点为对准通过后启用前推参考。",
         size=10.5, color="#42596d")
for ax in axes:
    ax.grid(axis="y", lw=.75, color="#dee6ec")
    ax.axvspan(0, .9, color="#e5eff6", alpha=.65)
    ax.axvline(0, color="#586c7d", lw=.9)
    ax.axvline(.9, color="#8da6ba", lw=.8, ls=":")
    ax.tick_params(length=0, pad=5)
    ax.set_xlim(-.12, 1.85)
for trace, t, label, color in runs:
    yz = np.linalg.norm(trace["position_error_m"][:, 1:], axis=1) * 1000
    axes[0].plot(t, yz, lw=1.85, color=color, label=label)
    axes[1].plot(t, trace["cap_peak_n"], lw=1.7, color=color)
    axes[2].plot(t, 1000*trace["travel_peak_m"], lw=1.7, color=color)
trace, t, *_ = runs[1]
axes[1].plot(t, trace["fingertip_peak_n"], lw=1.1, ls="--", color="#5089ae", label="持续对准时的中指接触力")
axes[1].legend(loc="upper right", frameon=False, fontsize=9.3)
axes[0].axhline(10, color="#566e81", lw=1.0, ls=":")
axes[0].set_ylim(0, 42)
axes[0].set_ylabel("键面内偏差（毫米）")
axes[1].set_ylim(-.5, 27)
axes[1].set_ylabel("键帽接触力（牛）")
axes[2].axhline(6, color="#566e81", lw=1.0, ls=":")
axes[2].set_ylim(-.5, 30)
axes[2].set_ylabel("键帽行程（毫米）")
axes[2].set_xlabel("相对前推放行时刻（秒）")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
           bbox_to_anchor=(.51, .876), ncol=2, frameon=False)
fig.text(.05, .038, "浅蓝表示参考逐渐放开的 0.9 秒。虚线分别表示 10 毫米对准范围、6 毫米虚拟按键触发线。接触力为仿真子步峰值。",
         size=9.3, color="#43576b")
fig.savefig(root / "前推持续对准_指尖误差与接触力.png", dpi=170, facecolor="white")
