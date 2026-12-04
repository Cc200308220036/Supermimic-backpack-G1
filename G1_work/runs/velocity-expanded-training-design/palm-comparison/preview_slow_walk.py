"""对比旧版与新版动作跟踪，随后按速度展示已选参考的实际跟踪。"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageOps

os.environ.setdefault("MUJOCO_GL", "egl")

from prepare_slow_walk import FPS, SOURCE, gait  # noqa: E402
from record import font  # noqa: E402
from render_detail import View  # noqa: E402

WIDTH, HEIGHT = 1200, 578
BG = "#17272f"
INK = "#f2f5f2"
ACCENT = "#b9e7d3"


@contextmanager
def encoder(path, size=(WIDTH, HEIGHT)):
    partial = path.with_suffix(".partial.mp4")
    with subprocess.Popen(
        [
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
            f"{size[0]}x{size[1]}",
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
        ],
        stdin=subprocess.PIPE,
    ) as process:
        try:
            yield process.stdin
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError("视频导出失败")
    partial.replace(path)


def main(dataset, output):
    report = json.loads((dataset / "metrics.json").read_text())
    chosen = {}
    for row in report["runs"]:
        if row["failed_checks"]:
            continue
        gear = row["target_m_s"]
        metrics = row["metrics"]
        err = abs(gear - metrics["tracked_m_s"])
        if gear not in chosen or err < chosen[gear][0]:
            chosen[gear] = (err, row)
    if 0.15 not in chosen:
        raise ValueError("缺少可回放的 0.15 米/秒片段")
    m, controller, _ = gait.scene()
    vid = View(m)
    layout = np.r_[np.arange(7), controller.qpos]
    header, title, note = font(30, True), font(21, True), font(17)

    def trace(row):
        with np.load(dataset / "tracking" / f"{row['clip_id']}.npz") as data:
            return data["poses"][::4], data["source_time_s"]

    def panel(img, position, pose, front, shape):
        q = np.zeros(m.nq)
        q[layout] = pose
        img.paste(
            ImageOps.fit(vid.frame(q, front), shape, Image.Resampling.LANCZOS), position
        )

    def shell(label, seconds):
        img = Image.new("RGB", (WIDTH, HEIGHT), BG)
        draw = ImageDraw.Draw(img)
        draw.text((24, 13), label, fill=INK, font=header)
        draw.text(
            (1176, 23), f"{seconds:05.2f} 秒　原速", fill=ACCENT, font=note, anchor="rt"
        )
        return img, draw

    with np.load(SOURCE / "修正前后实际跟踪轨迹.npz") as old_data:
        old = old_data["new_qpos"][::4]
    row = chosen[0.15][1]
    new, source_t = trace(row)
    old_speed = report["previous_metrics"]["tracked_m_s"]
    new_speed = row["metrics"]["tracked_m_s"]
    try:
        with encoder(output) as stream:
            for i in range(0, max(len(old), len(new)), 2):
                img, draw = shell("背包 G1　0.15 米/秒慢走对比", i / FPS)
                for col, (poses, label, speed, phase_time, boundaries) in enumerate(
                    (
                        (old, "原数据", old_speed, i / FPS, (1.14, 2.26, 12.38, 13.5)),
                        (
                            new,
                            "新数据",
                            new_speed,
                            source_t[min(i, len(new) - 1)],
                            (1, 2.5, 11, 12.5),
                        ),
                    )
                ):
                    x = 18 + col * 596
                    phase = ("站立", "起步", "恒速", "减速", "停稳")[
                        np.searchsorted(boundaries, phase_time)
                    ]
                    draw.text(
                        (x + 6, 65),
                        f"{label}　{phase}　恒速均值 {speed:.3f} 米/秒",
                        fill=INK,
                        font=title,
                    )
                    pose = poses[min(len(poses) - 1, i)]
                    panel(img, (x, 105), pose, True, (231, 432))
                    panel(img, (x + 233, 105), pose, False, (345, 432))
                    draw.text((x + 12, 115), "正面", fill="white", font=note)
                    draw.text((x + 245, 115), "侧面", fill="white", font=note)
                draw.text(
                    (24, 550), "同一动作跟踪权重，平地物理仿真", fill=ACCENT, font=note
                )
                stream.write(img.tobytes())

            ordered = [
                row
                for _, row in sorted(
                    chosen.values(), key=lambda pair: pair[1]["target_m_s"]
                )
            ]
            for start in range(0, len(ordered), 4):
                rows = ordered[start : start + 4]
                traces = [trace(row)[0] for row in rows]
                for i in range(0, 4 * FPS, 2):
                    img, draw = shell("背包 G1　各档恒速跟踪", i / FPS)
                    for col, (row, pose) in enumerate(zip(rows, traces, strict=True)):
                        x = 18 + col * 296
                        at = row["cruise_frames"][0] + FPS + i
                        panel(img, (x, 112), pose[at], False, (278, 405))
                        draw.text(
                            (x + 6, 65),
                            f"目标 {row['target_m_s']:.2f} 米/秒",
                            fill=INK,
                            font=title,
                        )
                        speed = row["metrics"]["tracked_m_s"]
                        draw.text(
                            (x + 6, 91),
                            f"跟踪均值 {speed:.3f} 米/秒",
                            fill=ACCENT,
                            font=note,
                        )
                    draw.text(
                        (24, 550),
                        "恒速段侧面，各片段从同一相对时间播放",
                        fill=ACCENT,
                        font=note,
                    )
                    stream.write(img.tobytes())
    finally:
        vid.renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.dataset, args.output)
