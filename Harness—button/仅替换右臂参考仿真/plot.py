"""绘制闭环仿真的指尖偏差和键帽行程。"""
from pathlib import Path
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
run = np.load(root / "执行记录.npz")
report = json.loads((root / "summary.json").read_text())
mask = (run["frame"] >= 0) & (run["frame"] < report["frames"])
t = run["frame"][mask] + 1
marker = run["marker"]
series = [(run[key][mask] - marker) * 1000 for key in ("ref_tip", "cmd_tip", "actual_tip")]
labels = ["输入参考", "模型目标角换算", "闭环仿真实测"]
colors = ["#788694", "#0177a5", "#08776a"]
styles = ["--", "-", "-"]
mpl.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 11, "axes.unicode_minus": False,
                     "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#8d99a6"})
fig, axes = plt.subplots(3, 2, figsize=(13.2, 8.7), gridspec_kw={"width_ratios": [1.2, 1]})
fig.subplots_adjust(top=.81, bottom=.12, left=.093, right=.966, wspace=.37, hspace=.42)
fig.text(.05, .947, "只替换右臂参考｜SuperMimic 与训练用软 PD", fontsize=21, weight="bold", color="#142638")
fig.text(.05, .898, "中位按键 A484  ·  229 帧全身闭环  ·  键帽行程达到触发条件，中指指尖偏离中心", color="#3c5366")
for ax in axes.flat:
    ax.grid(axis="y", lw=.7, color="#dce4e9")
    ax.axvspan(122, 150, color="#f8edda", zorder=0)
    ax.tick_params(length=0, pad=5)
    ax.set_xlim(92, 161)
for i, label in enumerate(("X 偏差（毫米）", "Y 偏差（毫米）", "Z 偏差（毫米）")):
    ax = axes[i, 0]
    ax.axhline(0, color="#adb5bc", lw=.75)
    for values, name, color, style in zip(series, labels, colors, styles, strict=True):
        ax.plot(t, values[:, i], ls=style, label=name, color=color, lw=1.85)
    ax.set_ylabel(label)
    window = (t >= 92) & (t <= 161)
    v = np.concatenate([values[window, i] for values in series])
    margin = max(5., .08 * np.ptp(v))
    ax.set_ylim(min(0., v.min()) - margin, max(0., v.max()) + margin)
right = axes[0, 1]
for values, color, style in zip(series, colors, styles, strict=True):
    right.plot(t, np.linalg.norm(values[:, 1:], axis=1), color=color, ls=style, lw=1.85)
right.axhline(10, color="#a35e21", lw=1., ls=":")
right.set_ylabel("键面内偏差（毫米）")
right.set_ylim(0, 1.10 * max(np.linalg.norm(v[window, 1:], axis=1).max() for v in series))
right = axes[1, 1]
travel = 1000 * run["travel"][mask]
right.plot(t, travel, color="#08776a", lw=1.85)
right.axhline(report["button_threshold_mm"], color="#a35e21", lw=1., ls=":")
right.set_ylabel("键帽行程（毫米）")
right = axes[2, 1]
right.plot(t, run["cap_force"][mask], color="#08776a", lw=1.85)
right.set_ylabel("键帽接触力（牛）")
for ax in axes[-1]:
    ax.set_xlabel("参考帧")
fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3, loc="upper center",
           bbox_to_anchor=(.47, .878), frameon=False)
fig.text(.048, .041, "偏差相对键帽中心。X 向前，Y 向左，Z 向上。浅黄色为计划按压段。模型输出的指尖由目标角和当拍仿真躯干姿态换算。",
         fontsize=9.7, color="#44586b")
fig.savefig(root / "指尖误差与键帽行程.png", dpi=165, facecolor="white")
