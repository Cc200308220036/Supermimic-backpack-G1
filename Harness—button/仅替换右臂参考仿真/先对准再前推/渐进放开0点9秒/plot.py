"""比较立即放行和逐渐放行的指尖偏差及键帽接触。"""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

path = Path(__file__).resolve().parent
runs = []
for folder, label, color in [(path.parent, "立即放开", "#9a6040"),
                             (path, "0.9 秒逐渐放开", "#08786b")]:
    summary = json.loads((folder / "summary.json").read_text())
    data = np.load(folder / "执行记录.npz")
    times = data["tick"] * summary["dt_s"] - summary["forward_start_s"]
    runs.append((data, times, label, color, summary))

mpl.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 11,
                     "axes.unicode_minus": False, "axes.spines.right": False,
                     "axes.spines.top": False, "axes.edgecolor": "#a6afb7"})
fig, axes = plt.subplots(3, 1, figsize=(11.8, 8.2), sharex=True)
fig.subplots_adjust(top=.82, bottom=.115, left=.115, right=.96, hspace=.35)
fig.text(.05, .946, "逐渐放开前推参考｜指尖偏差与键帽接触力", size=20,
         weight="bold", color="#173045")
fig.text(.05, .902, "同一键位、对准条件、SuperMimic 与训练用软 PD。时间零点为对准通过后启用前推参考。",
         size=10.5, color="#42596d")

for ax in axes:
    ax.grid(axis="y", lw=.75, color="#dee6ec")
    ax.axvspan(0, .9, color="#e5eff6", alpha=.7)
    ax.axvline(0, color="#586c7d", lw=.9)
    ax.axvline(.9, color="#8da6ba", lw=.8, ls=":")
    ax.tick_params(length=0, pad=5)
    ax.set_xlim(-.16, 1.84)
for data, times, label, color, _ in runs:
    plane = np.linalg.norm(data["position_error_m"][:, 1:], axis=1) * 1000
    axes[0].plot(times, plane, lw=1.8, color=color, label=label)
    axes[1].plot(times, data["cap_peak_n"], lw=1.65, color=color)
    axes[2].plot(times, 1000*data["travel_peak_m"], lw=1.65, color=color)
    i = int(np.argmax(data["cap_peak_n"]))
    axes[1].scatter(times[i], data["cap_peak_n"][i], s=20, color=color, zorder=3)
    axes[1].annotate(f"{data['cap_peak_n'][i]:.1f} 牛", (times[i],data["cap_peak_n"][i]),
                     xytext=(7,4), textcoords="offset points", color=color, fontsize=10)
data,times,*_ = runs[1]
axes[1].plot(times, data["fingertip_peak_n"], color="#5089ae", lw=1.12, ls="--",
             label="逐渐放开时的中指接触力")
axes[1].legend(loc="upper right", frameon=False, fontsize=9.3)
axes[0].axhline(10, color="#566e81", lw=1, ls=":")
axes[0].set_ylim(0,72)
axes[0].set_ylabel("键面内偏差（毫米）")
axes[1].set_ylim(-1,31)
axes[1].set_ylabel("键帽接触力（牛）")
axes[2].axhline(6, color="#566e81", lw=1, ls=":")
axes[2].set_ylim(-.8,30)
axes[2].set_ylabel("键帽行程（毫米）")
axes[2].set_xlabel("相对前推放行时刻（秒）")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
           bbox_to_anchor=(.51,.877), ncol=2, frameon=False)
fig.text(.05, .038, "浅蓝为渐进窗口。偏差图虚线为 10 毫米对准线，行程图虚线为虚拟按键的 6 毫米触发线。接触力为 MuJoCo 子步峰值。",
         size=9.4, color="#43576b")
fig.savefig(path / "渐进前推_指尖误差与接触力.png", dpi=170, facecolor="white")
