"""对照原始动捕、降速参考和实际跟踪，随后展示九档实际步态。"""

import argparse
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from retarget import DT, poses_of
from prepare_slow_walk import gait
from record import font
from render_detail import View

WIDTH, HEIGHT = 1200, 736
BG = "#16272f"
TEXT = "#f0f4f3"
ACCENT = "#a6dfcd"


def make_video(dataset, output):
    doc = json.loads((dataset / "metrics.json").read_text())
    admitted = {
        r["clip_id"]
        for r in json.loads((dataset / "selection.json").read_text())["clips"]
    }
    chosen = {}
    for row in doc["runs"]:
        if row["clip_id"] not in admitted:
            continue
        gear = row["target_m_s"]
        error = abs(row["metrics"]["tracked_m_s"] - gear)
        if gear not in chosen or error < chosen[gear][0]:
            chosen[gear] = error, row
    _, low = chosen[0.10]
    primary = low["source"]
    with np.load(primary["path"]) as data:
        start, end = primary["window"]
        raw = poses_of(data)[start:end]

    def load(row):
        name = row["clip_id"]
        with np.load(dataset / "clips" / f"{name}@0-{row['frames']}.npz") as d:
            ref = poses_of(d)
        with np.load(dataset / "tracking" / f"{name}.npz") as d:
            real = d["poses"][::4]
        return ref, real

    ref, real = load(low)
    m, c, _ = gait.scene()
    slots = np.r_[np.arange(7), c.qpos]
    view = View(m)
    big, medium, note = font(26, True), font(20, True), font(17)

    def canvas(title, t):
        img = Image.new("RGB", (WIDTH, HEIGHT), BG)
        draw = ImageDraw.Draw(img)
        draw.text((20, 12), title, fill=TEXT, font=big)
        draw.text((1178, 19), f"{t:.2f} 秒　原速", fill=ACCENT, font=note, anchor="rt")
        return img, draw

    def panel(img, x, y, row, front, size):
        pose = np.zeros(m.nq)
        pose[slots] = row
        img.paste(
            ImageOps.pad(
                view.frame(pose, front), size, Image.Resampling.LANCZOS, color=BG
            ),
            (x, y),
        )

    partial = output.with_suffix(".partial.mp4")
    command = [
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
        f"{WIDTH}x{HEIGHT}",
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
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(partial),
    ]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                stats = low["metrics"]
                labels = (
                    f"原片  {stats['source_speed_m_s']:.3f} 米/秒",
                    f"参考  {stats['reference_m_s']:.3f} 米/秒",
                    f"闭环跟踪  {stats['tracked_m_s']:.3f} 米/秒",
                )
                for i in range(0, len(real), 2):
                    frame, draw = canvas("0.10 米/秒　从原片到背包 G1 步态", i * DT)
                    for col, (series, label) in enumerate(
                        zip((raw, ref, real), labels, strict=True)
                    ):
                        x = 15 + col * 395
                        draw.text((x + 5, 59), label, fill=TEXT, font=medium)
                        q = series[min(len(series) - 1, i)]
                        for y, front, name in (
                            (92, True, "正面"),
                            (405, False, "侧面"),
                        ):
                            panel(frame, x, y, q, front, (380, 305))
                            draw.text((x + 10, y + 8), name, fill=TEXT, font=note)
                        if col == 0 and i >= len(series):
                            draw.text((x + 10, 374), "原片结束", fill=TEXT, font=note)
                    encoder.stdin.write(frame.tobytes())
                rows = [
                    row
                    for _, row in sorted(
                        chosen.values(), key=lambda item: item[1]["target_m_s"]
                    )
                ]
                for start in range(0, len(rows), 3):
                    current = rows[start : start + 3]
                    traces = [load(row)[1] for row in current]
                    for i in range(0, min(150, *(len(q) for q in traces)), 2):
                        frame, draw = canvas("背包 G1　各档实际跟踪", i * DT)
                        for col, (row, trace) in enumerate(
                            zip(current, traces, strict=True)
                        ):
                            x = 15 + col * 395
                            speed = row["metrics"]["tracked_m_s"]
                            draw.text(
                                (x + 5, 57),
                                f"参考 {row['target_m_s']:.2f}　实际 {speed:.3f} 米/秒",
                                fill=TEXT,
                                font=note,
                            )
                            for y, front in ((92, True), (405, False)):
                                panel(frame, x, y, trace[i], front, (380, 305))
                        encoder.stdin.write(frame.tobytes())
            finally:
                encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("视频导出失败")
        partial.replace(output)
    finally:
        view.renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make_video(args.dataset, args.output)
