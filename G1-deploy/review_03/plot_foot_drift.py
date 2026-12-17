"""从第三轮仿真轨迹绘制足位与接触机制图。"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


ROOT = Path(__file__).resolve().parent


def main():
    with (ROOT / "foot_drift_timeseries.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    cases = {(rounds, back): [r for r in rows if (int(r["model_round"]), int(r["pelvis_back_mm"])) == (rounds, back)]
             for rounds in (76000, 84000) for back in (0, 40)}

    def values(data, *fields):
        vector = np.array([[float(r[k]) for k in fields] for r in data])
        return vector[:, 0] if len(fields) == 1 else vector

    installed = {font.name for font in font_manager.fontManager.ttflist}
    family = "Noto Sans CJK SC" if "Noto Sans CJK SC" in installed else "Noto Sans CJK JP"
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "figure.dpi": 130})
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    palette = {76000: "#1e5974", 84000: "#a54832"}
    for (number, back), trace in cases.items():
        axes[0, 0].plot(values(trace, "time_s"), values(trace, "relative_foot_mm"),
                        color=palette[number], ls="-" if back else "--",
                        label=f"{number} 轮 · 后移 {back} mm")
    axes[0, 0].axhline(70, color="#666666", lw=1, ls=":", label="站立判定值")
    axes[0, 0].set(title="四组仿真的足间相对位移", ylabel="相对位移（毫米）", xlabel="交接后时间（秒）")
    axes[0, 0].legend(frameon=False, ncol=2, fontsize=8)

    data = cases[76000, 40]
    time = values(data, "time_s")
    delta = values(data, "relative_dx_mm", "relative_dy_mm")
    axis = delta[-1] / np.linalg.norm(delta[-1])
    material = (values(data, "left_contact_translation_x_mm", "left_contact_translation_y_mm") -
                values(data, "right_contact_translation_x_mm", "right_contact_translation_y_mm"))
    turning = (values(data, "left_rotation_translation_x_mm", "left_rotation_translation_y_mm") -
               values(data, "right_rotation_translation_x_mm", "right_rotation_translation_y_mm"))
    axes[0, 1].plot(time, delta @ axis, color="#292929", lw=2, label="实测仿真站点")
    axes[0, 1].plot(time, material @ axis, color="#26808a", ls="--", label="接触点材料运动贡献")
    axes[0, 1].plot(time, turning @ axis, color="#b5653a", label="脚掌转动贡献")
    axes[0, 1].set(title="76000 轮 · 后移 40 mm：位移分解", ylabel="沿最终漂移方向的分量（毫米）",
                   xlabel="交接后时间（秒）")
    axes[0, 1].legend(frameon=False, fontsize=8)

    for side, label, color in (("left", "左脚", "#1e5974"), ("right", "右脚", "#a54832")):
        y = values(data, f"{side}_drift_y_mm")
        axes[1, 0].plot(time, y, color=color, label=f"{label}站点")
        speed = values(data, f"{side}_slip_mm_s")
        axes[1, 1].plot(time, speed, color=color, alpha=.9, label=f"{label}接触点")
    for axis_ in axes[1]:
        axis_.axvline(2.802, color="#777777", lw=1, ls="--")
        axis_.axvline(13.882, color="#777777", lw=1, ls=":")
        axis_.legend(frameon=False, fontsize=8)
        axis_.set(xlabel="交接后时间（秒）")
    axes[1, 0].set(title="左右足站点逐渐外移", ylabel="世界横向位移（毫米）")
    axes[1, 1].set(title="承载接触点的相对切向速度", ylabel="法向力加权速度（毫米/秒）")
    for axis_ in axes.flat:
        axis_.grid(axis="y", color="#dddddd", alpha=.6, lw=.5)
    figure.savefig(ROOT / "foot_drift_overview.png", dpi=165)


if __name__ == "__main__":
    main()
