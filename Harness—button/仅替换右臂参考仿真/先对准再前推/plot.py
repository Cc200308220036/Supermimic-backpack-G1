"""绘制对准、放行和按压的时间顺序。"""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

folder = Path(__file__).resolve().parent
summary = json.loads((folder / "summary.json").read_text())
data = np.load(folder / "执行记录.npz")
t = data["tick"] * summary["dt_s"]
error = data["position_error_m"] * 1000
yz = np.linalg.norm(error[:, 1:], axis=1)
align = data["stage"] == "对准"
push = data["stage"] == "前推"
release = summary["forward_start_s"]
contact = np.flatnonzero(data["cap_peak_n"] > .01)[0]
peak = int(np.argmax(data["cap_peak_n"]))
mpl.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 10.5, "axes.unicode_minus": False,
                     "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#98a2ac"})
fig, ax = plt.subplots(3, 1, figsize=(11.5, 8), sharex=True)
fig.subplots_adjust(top=.845, bottom=.117, left=.115, right=.965, hspace=.35)
fig.text(.05, .952, "先对准再前推｜放行后指尖再次偏离", size=20, weight="bold", color="#1b3041")
fig.text(.05, .904, "SuperMimic ＋训练用软 PD  ·  第 94 帧等待对准  ·  只调整参考输入", size=11, color="#405466")

for axis in ax:
    axis.grid(axis="y", color="#dbe3ea", alpha=.9)
    axis.axvspan(t[align][0], release, color="#e3edf4", alpha=.8)
    axis.axvspan(release, t[push][-1], color="#f7ead5", alpha=.8)
    axis.axvline(release, color="#775724", lw=1.)
    axis.tick_params(length=0, pad=5)
    axis.set_xlim(1.45, 5.8)
ax[0].plot(t, yz, lw=1.8, color="#067b70")
ax[0].axhline(10, color="#a85f24", ls=":", lw=1.)
ax[0].scatter([release], [summary["align_last_yz_mm"]], color="#a85f24", zorder=4, s=22)
ax[0].annotate("放行前 9.6 毫米", (release, summary["align_last_yz_mm"]), xytext=(-122, 22),
               textcoords="offset points", arrowprops=dict(arrowstyle="-", color="#a85f24"), color="#794513")
ax[0].set_ylim(0,105)
ax[0].set_ylabel("键面内偏差（毫米）")
ax[1].plot(t, error[:,1], color="#17729b", lw=1.6, label="Y 横向")
ax[1].plot(t, error[:,2], color="#087b71", lw=1.6, label="Z 高度")
ax[1].axhline(0, color="#9aa6ae", lw=.65)
ax[1].legend(loc="upper right", ncol=2, frameon=False)
ax[1].set_ylim(-75,90)
ax[1].set_ylabel("指尖偏差（毫米）")
ax[2].plot(t, data["cap_peak_n"], color="#087b71", label="键帽接触力", lw=1.65)
ax[2].plot(t, data["fingertip_peak_n"], color="#83929f", ls="--", lw=1.1, label="中指指尖接触力")
ax[2].scatter(t[contact], data["cap_peak_n"][contact], color="#aa652d", zorder=4, s=19)
ax[2].annotate("首次接触", (t[contact], data["cap_peak_n"][contact]), xytext=(-55, 15),
               textcoords="offset points", color="#735028")
ax[2].annotate("峰值 26.4 牛", (t[peak], data["cap_peak_n"][peak]), xytext=(12, -2),
               textcoords="offset points", color="#24524e")
ax[2].legend(loc="upper left", ncol=2, frameon=False)
ax[2].set_ylabel("接触力（牛）")
ax[2].set_ylim(-.75,31.)
ax[2].set_xlabel("动作开始后时间（秒）")
ax[2].xaxis.set_major_locator(MultipleLocator(.5))
fig.text(.05, .036, "浅蓝为键前对准，浅橙为前推和计划按压。接触力取每个控制周期内 MuJoCo 子步峰值。",
         size=9.8, color="#405466")
fig.savefig(folder / "对准前推_指尖误差与接触力.png", dpi=165, facecolor="white")
