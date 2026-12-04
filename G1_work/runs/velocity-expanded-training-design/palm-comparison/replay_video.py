"""并排回放原模型和两组末轮模型，从站姿起步及行走降速进入 0.15 米/秒。"""

from pathlib import Path
import os
import subprocess

# 现有回放模块在导入时读取图形设置。
# ruff: noqa: E402

import numpy as np
import torch
from PIL import Image, ImageDraw

os.environ.setdefault("MUJOCO_GL", "egl")
from evaluate import CFG, OUT, ROOT, c, slow_route, STAND_ROUTE, SLOWDOWN_ROUTE
from compare_steady_sources import View, arms, record


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    device = c.setup_device("cuda:0")
    actor, rep, _ = c.evaluation_actor(
        c.STANDING_POSE, c.DISTILLATION_CHECKPOINTS / "step-080000", device
    )
    paths = [
        Path(CFG["initialize_from"]),
        *[
            next((ROOT / g).glob("logs/*/*/checkpoints/step-002000"))
            for g in ("weight-0", "weight-005")
        ],
    ]
    sims = c.SpeedSimulation(c.STANDING_POSE, np.zeros((2, 3)), np.zeros(2), device)
    period = torch.tensor([STAND_ROUTE, SLOWDOWN_ROUTE], device=device)
    ticks = torch.arange(610, device=device)[:, None]
    commands = slow_route(ticks, period, torch.full((2,), 0.15, device=device))
    poses = []
    try:
        for path in paths:
            actor.load_state_dict(c.load_actor(path / "actor.pt"))
            s = sims.reset()
            alive = torch.ones(2, dtype=torch.bool, device=device)
            frames = []
            for command in commands:
                sims.goal[:, 0] = command
                s = sims.advance(actor, rep, s, alive)
                frames.append(sims.raw.sim.data.qpos.clone())
            if not alive.all():
                raise RuntimeError("录像时段内发生跌倒")
            poses.append(torch.stack(frames).cpu().numpy())
    finally:
        sims.env.close()
    model, _, _ = arms.gait.scene()
    view = View(model)
    movie = subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1080x712",
            "-r",
            "25",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(OUT / "慢走掌姿对比.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for route, start in ((0, 100), (1, 300)):
            for frame in range(start - 50, start + 250, 2):
                img = Image.new("RGB", (1080, 712), "#16242c")
                draw = ImageDraw.Draw(img)
                entry = "站姿起步" if route == 0 else "从 0.30 米/秒降速"
                phase = "变速" if frame < start else "恒速"
                draw.text(
                    (16, 6),
                    f"{entry}　目标 0.15 米/秒　{phase}　仿真 {(frame + 1) * 0.02:.2f} 秒",
                    font=record.font(23, True),
                    fill="white",
                )
                for col, (label, data) in enumerate(
                    zip(
                        ("原第 4 万轮", "系数 0 · 2,000 轮", "系数 0.05 · 2,000 轮"),
                        poses,
                    )
                ):
                    x = col * 360
                    draw.text(
                        (x + 14, 40), label, font=record.font(20, True), fill="#d0e0df"
                    )
                    for row, front in enumerate((True, False)):
                        img.paste(
                            view.frame(data[frame, route], front).resize((360, 322)),
                            (x, 68 + 322 * row),
                        )
                movie.stdin.write(img.tobytes())
    finally:
        movie.stdin.close()
        status = movie.wait()
        view.renderer.close()
    if status:
        raise RuntimeError(f"视频导出返回 {status}")


if __name__ == "__main__":
    main()
