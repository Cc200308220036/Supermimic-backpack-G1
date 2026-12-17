"""用原生 MuJoCo 录制指定键位的全身动作和右手近景。"""

import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

from scripts.eval_sim2sim_grid import CONTROL_PERIOD_S, NativeTrial

EXAMPLES = ((0.38, -0.35, -0.35), (0.435, -0.085, 0.18), (0.58, 0.10, 0.60))
LATERAL_EXAMPLES = ((0.38, -0.75, 0.44), (0.38, 0.65, 0.58))
PHASES = ("接近键位", "推按", "收手", "回站判稳")
REASONS = {"force": "反力", "feedback_loss": "反馈中断", "push_timeout": "推按超时"}
INK, MUTED, GREEN, AMBER = "#eff5f4", "#abc0c4", "#80e3be", "#ffbd79"
SIZE = (1280, 720)
FPS = round(1 / CONTROL_PERIOD_S)


def camera(center, distance, azimuth):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = center
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, -10
    return cam


class EpisodeView:
    def __init__(self, trial, renderer, fonts, point, index, total, lateral):
        self.trial, self.renderer, self.fonts = trial, renderer, fonts
        face = trial.pose[:3] + point
        self.lateral = lateral
        self.wide = camera((0.15, point[1] / 2 if lateral else -0.05, 0.72), 2.15, 65)
        self.close = camera(face, 0.51, 58)
        self.point, self.height = point, face[2]
        self.index, self.total = index, total

    def frame(self, data, time_s, stage, force, drift, truth, trigger, reason):
        r, m = self.renderer, self.trial.model
        r.update_scene(data, camera=self.wide)
        image = Image.new("RGB", SIZE, "#12232c")
        image.paste(Image.fromarray(r.render()), (24, 88))
        r.update_scene(data, camera=self.close)
        # 在近景中叠加求解器使用的右手胶囊，保留手部外观与实际接触面的差别。
        hand = self.trial.hand
        geom = r.scene.geoms[r.scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            m.geom_type[hand],
            m.geom_size[hand],
            data.geom_xpos[hand],
            data.geom_xmat[hand],
            np.array([0.25, 0.95, 0.83, 0.32], dtype=np.float32),
        )
        r.scene.ngeom += 1
        inset = ImageOps.fit(Image.fromarray(r.render()), (474, 220))
        image.paste(inset, (782, 88))
        draw = ImageDraw.Draw(image)

        def label(x, y, value, size=20, color=INK):
            draw.text((x, y), value, font=self.fonts[size], fill=color, anchor="lt")

        label(24, 15, "G1   横移后按键" if self.lateral else "G1   原地全身按键", 34)
        label(
            25,
            57,
            f"原生 MuJoCo 仿真   /   第 {self.trial.policy.step.iteration:,} 轮   /   收手设定 {self.trial.cfg['stop_force_n']:g} N",
            18,
            MUTED,
        )
        label(
            782,
            28,
            f"键位 {self.index} / {self.total}       键心离地 {self.height:.2f} m",
            24,
        )
        draw.rounded_rectangle((792, 97, 1067, 124), radius=5, fill="#172e38")
        label(800, 102, "近景  ·  淡青色为右手接触面", 18)
        draw.rectangle((782, 308, 1255, 639), fill="#1d323c")
        moving = isinstance(stage, str)
        label(798, 326, stage if moving else PHASES[stage], 28, GREEN)
        label(1100, 331, f"t = {time_s:.2f} s", 22)
        draw.line((798, 369, 1238, 369), fill="#49626a")
        label(798, 383, "键帽行程", 18, MUTED)
        label(1019, 383, "估算法向推力", 18, MUTED)
        label(798, 411, f"{data.qpos[self.trial.slide] * 1000:.1f} mm", 28)
        label(1019, 411, "—" if force is None else f"{force:.1f} N", 28)
        rows = (
            (
                "收手指令",
                "—" if trigger is None else f"{REASONS[reason]}   {trigger:.3f} s",
                AMBER,
            ),
            ("有效按压", "—" if truth is None else f"{truth:.3f} s", GREEN),
            (
                "双足中点换位距离" if moving else "起按后足部最大位移",
                f"{drift * 1000:.1f} mm",
                INK,
            ),
        )
        for i, (name, value, color) in enumerate(rows):
            y = 469 + i * 40
            label(798, y, name, 20, MUTED)
            label(1040, y, value, 20, color)
        label(798, 604, "有效按压需右手接触且压入 6 mm 持续 40 ms", 18, MUTED)
        x, y, z = self.point
        label(
            24,
            656,
            f"相对初始骨盆（米）    X {x:+.3f}      Y {y:+.3f}      Z {z:+.3f}",
            22,
        )
        label(24, 691, "X 向前     Y 向左     Z 向上", 18, MUTED)
        label(795, 661, "动作 1 倍速   /   仿真时钟见右上", 20, MUTED)
        return image


def record(weights, output, points, *, lateral=False):
    torch.set_num_threads(1)
    trial = NativeTrial(weights, firm_stop=True)
    if lateral:
        from scripts.lateral_reach import LateralReach

        approach = LateralReach(trial)
    m = trial.model
    m.geom_rgba[trial.wall] = (0.30, 0.43, 0.51, 1)
    m.geom_rgba[trial.cap] = (1.0, 0.42, 0.04, 1)
    m.vis.headlight.ambient[:] = 0.48
    font = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "Noto Sans CJK SC"], text=True
    )
    fonts = {size: ImageFont.truetype(font, size) for size in (18, 20, 22, 24, 28, 34)}
    output.parent.mkdir(parents=True, exist_ok=True)
    episodes = []
    with TemporaryDirectory(dir=output.parent) as work:
        movie = Path(work) / "video.mp4"
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x720",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(movie),
        ]
        with (
            mujoco.Renderer(m, height=552, width=736) as renderer,
            subprocess.Popen(command, stdin=subprocess.PIPE) as encoder,
        ):
            for i, point in enumerate(points, start=1):
                view = EpisodeView(
                    trial,
                    renderer,
                    fonts,
                    point,
                    i,
                    len(points),
                    lateral and approach.needs_move(point[1]),
                )
                last = None

                def capture(*sample):
                    nonlocal last
                    last = view.frame(*sample)
                    encoder.stdin.write(last.tobytes())

                result = (
                    approach.run(point, capture)
                    if lateral
                    else trial.run(point, "force", on_frame=capture)
                )
                episodes.append(result)
                draw = ImageDraw.Draw(last)
                draw.rectangle((782, 640, 1256, 704), fill="#1d323c")
                status = "按压、回弹、回站完成" if result["success"] else "本回合未完成"
                draw.text(
                    (798, 659),
                    status,
                    font=fonts[24],
                    fill=GREEN if result["success"] else AMBER,
                    anchor="lt",
                )
                for _ in range(FPS):
                    encoder.stdin.write(last.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("录像编码失败")
        movie.replace(output)
    report = dict(
        checkpoint=str(weights.resolve()),
        iteration=trial.policy.step.iteration,
        engine=f"MuJoCo {mujoco.__version__}",
        timestep_s=m.opt.timestep,
        control_period_s=CONTROL_PERIOD_S,
        video_fps=FPS,
        end_card_s=1,
        speed=1.0,
        lateral=lateral,
        wall_yaw_deg=0,
        force=trial.cfg,
        episodes=episodes,
    )
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--lateral", action="store_true", help="超出原左右范围时先横移，站稳后按键"
    )
    parser.add_argument(
        "--target",
        nargs=3,
        type=float,
        action="append",
        metavar=("X", "Y", "Z"),
        help="键心在初始水平骨盆系的位置（米），可重复指定",
    )
    args = parser.parse_args()
    if args.output.suffix.lower() != ".mp4":
        parser.error("输出路径请使用 .mp4 扩展名")
    if args.target and not np.isfinite(args.target).all():
        parser.error("目标坐标需要有限数值")
    print(
        json.dumps(
            record(
                args.checkpoint,
                args.output,
                args.target or (LATERAL_EXAMPLES if args.lateral else EXAMPLES),
                lateral=args.lateral,
            ),
            indent=2,
        )
    )
