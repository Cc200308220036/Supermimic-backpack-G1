"""对照同源片段的前后两版闭环步态。"""

import argparse
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from retarget import DT
from prepare_slow_walk import gait
from record import font
from render_detail import View

SIZE = (1200, 640)
BG = "#18272f"
WHITE = "#eff5f2"


def admitted(dataset):
    rows = json.loads((dataset / "metrics.json").read_text())["runs"]
    files = json.loads((dataset / "selection.json").read_text())["clips"]
    names = {r["clip_id"] for r in files}
    return [r for r in rows if r["clip_id"] in names]


def choose(old, new, gear):
    pool = [r for r in old if r["target_m_s"] == gear]
    old_row = min(pool, key=lambda r: abs(r["metrics"]["tracked_m_s"] - gear))
    new_row = next(
        r
        for r in new
        if r["target_m_s"] == gear and r["source"]["id"] == old_row["source"]["id"]
    )
    return old_row, new_row


def render(previous, revised, output):
    old, new = admitted(previous), admitted(revised)
    model, controller, _ = gait.scene()
    ordering = np.r_[np.arange(7), controller.qpos]
    knees = [
        7 + controller.layout["joint_names"].index(f"{s}_knee_joint")
        for s in ("left", "right")
    ]
    renderer = View(model)
    title, label, note = font(28, True), font(21, True), font(17)
    pending = output.with_suffix(".partial.mp4")

    def prepare(folder, row):
        with np.load(folder / "tracking" / f"{row['clip_id']}.npz") as trace:
            lo, hi = row["cruise_frames"]
            return trace["poses"][::4][1:][lo : hi + 1], trace["force"][
                lo : hi + 1
            ] > 10

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1200x640",
        "-r",
        "25",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "fast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(pending),
    ]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            try:
                for gear in (0.10, 0.15, 0.30, 0.50):
                    cases = choose(old, new, gear)
                    series = [
                        prepare(folder, row)
                        for folder, row in zip((previous, revised), cases, strict=True)
                    ]
                    knee_median = [
                        np.median(np.degrees(q[:, knees]), axis=0) for q, _ in series
                    ]
                    count = min(*(len(poses) for poses, _ in series), 300)
                    for i in range(0, count, 2):
                        img = Image.new("RGB", SIZE, BG)
                        draw = ImageDraw.Draw(img)
                        draw.text(
                            (20, 13),
                            f"背包 G1　目标 {gear:.2f} 米/秒",
                            font=title,
                            fill=WHITE,
                        )
                        draw.text(
                            (1178, 23),
                            f"{i * DT:.2f} 秒　原速",
                            font=note,
                            fill="#a6dfcd",
                            anchor="rt",
                        )
                        for side, ((q, support), row, median) in enumerate(
                            zip(series, cases, knee_median, strict=True)
                        ):
                            x = 15 + side * 596
                            speed = row["metrics"]["tracked_m_s"]
                            draw.text(
                                (x + 5, 62),
                                f"{('上一版', '修订版')[side]}　实际均速 {speed:.3f} 米/秒",
                                font=label,
                                fill=WHITE,
                            )
                            pose = np.zeros(model.nq)
                            pose[ordering] = q[i]
                            for offset, width, front in (
                                (0, 237, True),
                                (239, 343, False),
                            ):
                                img.paste(
                                    ImageOps.fit(
                                        renderer.frame(pose, front),
                                        (width, 438),
                                        Image.Resampling.LANCZOS,
                                    ),
                                    (x + offset, 105),
                                )
                                draw.text(
                                    (x + offset + 10, 114),
                                    "正面" if front else "侧面",
                                    font=note,
                                    fill=WHITE,
                                )
                            draw.text(
                                (x + 6, 554),
                                f"左／右膝角中值　{median[0]:.1f}° ／ {median[1]:.1f}°",
                                font=note,
                                fill=WHITE,
                            )
                            for foot, (name, contact) in enumerate(
                                zip(("左脚", "右脚"), support[i], strict=True)
                            ):
                                dx = x + 9 + foot * 107
                                draw.ellipse(
                                    (dx, 585, dx + 12, 597),
                                    fill="#7bd6a0" if contact else "#526269",
                                )
                                draw.text((dx + 19, 579), name, font=note, fill=WHITE)
                        draw.text(
                            (20, 612),
                            "同一原片、动作跟踪权重及平地条件　圆点亮起表示承重",
                            font=note,
                            fill="#a6dfcd",
                        )
                        encoder.stdin.write(img.tobytes())
            finally:
                encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("视频导出失败")
        pending.replace(output)
    finally:
        renderer.renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("revised", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.previous, args.revised, args.output)
