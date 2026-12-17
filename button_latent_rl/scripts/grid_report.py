"""从已经落盘的成对原始记录复核统计并绘制逐点结果。"""

import csv
from itertools import product
import json
import numpy as np


def summarize(rows):
    def counts(rr):
        triggered = [r for r in rr if r["trigger"] in ("force", "travel")]
        return dict(
            n=len(rr),
            triggers=len(triggered),
            physical_press=sum(r["physical_press"] for r in rr),
            returned=sum(r["end"] == "settled" for r in rr),
            success=sum(r["success"] for r in rr),
            trigger_without_press=sum(not r["physical_press"] for r in triggered),
            premature=sum(
                r["physical_press_s"] is None
                or r["trigger_s"] + 1e-9 < r["physical_press_s"]
                for r in triggered
            ),
            missed=sum(
                r["physical_press"] and r["trigger"] not in ("force", "travel")
                for r in rr
            ),
            fallback=sum(r["trigger"] in ("feedback_loss", "push_timeout") for r in rr),
            wall_hits=sum(r["wall_hit"] for r in rr),
            falls=sum(r["end"] == "fall" for r in rr),
            over_30mm=sum(r["max_foot_mm"] >= 30 for r in rr),
            mean_peak_foot_mm=np.mean([r["max_foot_mm"] for r in rr]),
        )

    return {
        mode: {
            k: counts([r for r in rows if r["mode"] == mode and test(r["z_m"])])
            for k, test in {
                "all": lambda z: True,
                "low": lambda z: z <= -0.15,
                "mid": lambda z: -0.15 < z <= 0.30,
                "high": lambda z: z > 0.30,
            }.items()
        }
        for mode in ("travel", "force")
    }


def report(folder, metadata):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch

    rows = []
    for row in csv.DictReader((folder / "grid.csv").open()):
        for key, v in row.items():
            if v in ("True", "False"):
                row[key] = v == "True"
            elif not v:
                row[key] = None
            elif key not in ("mode", "trigger", "end", "end_stage"):
                row[key] = float(v)
        rows.append(row)
    xs, ys, zs = metadata["axes_m"]
    lookup = {(r["x_m"], r["y_m"], r["z_m"], r["mode"]): r for r in rows}
    assert len(rows) == len(lookup) == 280 and set(lookup) == set(
        product(xs, ys, zs, ("travel", "force"))
    )
    results = summarize(rows)
    paired = {"both": 0, "travel_only": 0, "force_only": 0, "neither": 0}
    for point in product(xs, ys, zs):
        a, b = (lookup[(*point, m)]["success"] for m in ("travel", "force"))
        paired[
            "both"
            if a and b
            else "travel_only"
            if a
            else "force_only"
            if b
            else "neither"
        ] += 1
    for mode in results:
        rr = [r for r in rows if r["mode"] == mode]
        results[mode]["all"].update(
            over_travel_20mm=sum(r["max_stroke_mm"] > 20 for r in rr),
            max_stroke_mm=max(r["max_stroke_mm"] for r in rr),
        )
    (folder / "summary.json").write_text(
        json.dumps(
            dict(**metadata, results=results, paired=paired), indent=2, allow_nan=False
        )
        + "\n"
    )
    colors = ["#a93d35", "#edb84e", "#a4b8cb", "#277766"]
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "sans-serif"]
    labels = [
        "未有效按压且未回站",
        "已回站，未有效按压",
        "有效按压，回合未完成",
        "有效按压并回站",
    ]
    fig, axes = plt.subplots(
        2, 4, figsize=(12, 6), sharex=True, sharey=True, layout="constrained"
    )
    for i, mode in enumerate(("travel", "force")):
        for j, x in enumerate(xs):
            ax = axes[i, j]
            image = []
            for z in zs:
                line = []
                for y in ys:
                    r = lookup[x, y, z, mode]
                    line.append(
                        3
                        if r["success"]
                        else 2
                        if r["physical_press"]
                        else int(r["end"] == "settled")
                    )
                image.append(line)
            ax.imshow(
                image,
                origin="lower",
                aspect="auto",
                cmap=ListedColormap(colors),
                norm=BoundaryNorm(np.arange(-0.5, 4.5), 4),
            )
            if i == 0:
                ax.set_title(f"前向 {x:.2f} 米")
            if j == 0:
                ax.set_ylabel(("行程触发" if mode == "travel" else "反力触发") + "\n高度（米）")
            ax.set_yticks(range(len(zs)), [f"{v:.2f}" for v in zs])
            ax.set_xticks(range(len(ys)), [f"{v:.2f}" for v in ys], rotation=35)
    fig.supxlabel("左右位置（米）")
    fig.legend(
        handles=[Patch(color=color, label=label) for color, label in zip(colors, labels)],
        loc="outside upper center",
        ncol=4,
    )
    fig.savefig(folder / "grid.png", dpi=160)
    plt.close(fig)
