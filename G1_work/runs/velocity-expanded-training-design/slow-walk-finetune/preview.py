"""同步展示原速度分支与补训后速度分支、指令曲线及机器人姿态。"""

import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import uniform_filter1d

from evaluate import DT, FPS, RUN, gait
from record import font
from render_detail import View

W, H = 1200, 704
BG, WHITE = "#16262d", "#eef5f2"
BEFORE, AFTER = "#ffbc83", "#82ddc0"


def preview(label, output, tracks=RUN / "evaluation", before=None, labels=None):
    model, _, _ = gait.scene()
    view = View(model)
    headline = font(28, True)
    medium = font(20, True)
    small = font(16)
    if labels is None:
        labels = (
            ("原匹配 250 轮", "修正匹配 250 轮") if before else ("补训前", "补训后")
        )
    before = before or tracks / "parent"
    temporary = output.with_suffix(".partial.mp4")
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
        f"{W}x{H}",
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
        str(temporary),
    ]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            try:
                for route, description in (
                    ("slow", "6 秒连续升降速"),
                    ("fast", "3 秒连续升降速"),
                ):
                    with (
                        np.load(before / f"{route}-0.npz") as old,
                        np.load(tracks / label / f"{route}-0.npz") as new,
                    ):
                        poses = [old["qpos"], new["qpos"]]
                        goal, phase = old["commands"][:, 0], old["phase"]
                        np.testing.assert_array_equal(old["commands"], new["commands"])
                        np.testing.assert_array_equal(phase, new["phase"])
                        low = float(goal[phase == "低速保持"][0])
                        v = [
                            uniform_filter1d(
                                trace.get("along_line_speed", trace["velocity"][:, 0]),
                                FPS // 2,
                                mode="nearest",
                            )
                            for trace in (old, new)
                        ]
                    canvas, project = speed_plot(goal, v, small, low, labels)
                    for i in range(0, len(goal), 2):
                        frame = canvas.copy()
                        draw = ImageDraw.Draw(frame)
                        draw.text(
                            (20, 12),
                            f"背包 G1　{low:.2f}～0.50 米/秒　{description}",
                            fill=WHITE,
                            font=headline,
                        )
                        draw.text(
                            (1175, 21),
                            f"{phase[i]}　{i * DT:05.2f} 秒",
                            fill=WHITE,
                            font=medium,
                            anchor="rt",
                        )
                        for col, (poses_i, speed, color, title) in enumerate(
                            zip(
                                poses,
                                v,
                                (BEFORE, AFTER),
                                labels,
                                strict=True,
                            )
                        ):
                            x = 18 + col * 597
                            if i >= len(speed):
                                draw.text(
                                    (x + 6, 58),
                                    f"{title}　已结束",
                                    fill=color,
                                    font=medium,
                                )
                            else:
                                draw.text(
                                    (x + 6, 58),
                                    f"{title}　实速 {speed[i]:.3f} 米/秒",
                                    fill=color,
                                    font=medium,
                                )
                            q = poses_i[min(i + 1, len(poses_i) - 1)]
                            for front, offset, width in (
                                (True, 0, 237),
                                (False, 239, 340),
                            ):
                                image = ImageOps.fit(
                                    view.frame(q, front),
                                    (width, 390),
                                    Image.Resampling.LANCZOS,
                                )
                                frame.paste(image, (x + offset, 91))
                                draw.text(
                                    (x + offset + 10, 100),
                                    "正面" if front else "侧面",
                                    fill=WHITE,
                                    font=small,
                                )
                        draw.text(
                            (20, 493),
                            f"当前指令 {goal[i]:.3f} 米/秒",
                            fill=WHITE,
                            font=small,
                        )
                        x, y = project(i, goal[i])
                        draw.line((x, 530, x, 670), fill=WHITE)
                        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=WHITE)
                        proc.stdin.write(frame.tobytes())
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError("视频编码失败")
        temporary.replace(output)
    finally:
        view.renderer.close()


def speed_plot(goal, measured, small, low, labels):
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)
    left, right, top, bottom = 76, 1175, 528, 669

    def point(i, speed):
        return left + i * (right - left) / (len(goal) - 1), bottom - (
            speed + 0.05
        ) / 0.65 * (bottom - top)

    for level in (0, low, 0.3, 0.5):
        _, y = point(0, level)
        draw.line((left, y, right, y), fill="#3b5058")
        draw.text((63, y), f"{level:.2f}", anchor="rm", fill="#c7d3d1", font=small)
    draw.text(
        (1175, 685),
        "实速用 0.5 秒滑动平均，原速画面",
        anchor="rm",
        fill="#c7d3d1",
        font=small,
    )
    for x, color, name in zip(
        (440, 690, 900),
        (WHITE, BEFORE, AFTER),
        ("指令", *labels),
        strict=True,
    ):
        draw.line((x, 504, x + 30, 504), fill=color, width=3)
        draw.text((x + 38, 493), name, font=small, fill=color)
    for seq, color in zip((goal, *measured), (WHITE, BEFORE, AFTER), strict=True):
        draw.line([point(i, val) for i, val in enumerate(seq)], fill=color, width=2)
    return canvas, point


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("output", type=Path)
    parser.add_argument("--tracking", type=Path, default=RUN / "evaluation")
    parser.add_argument("--before", type=Path, help="用于对照的原匹配评测目录")
    parser.add_argument("--labels", nargs=2, metavar=("原权重简称", "新权重简称"))
    args = parser.parse_args()
    preview(args.label, args.output, args.tracking, args.before, args.labels)
