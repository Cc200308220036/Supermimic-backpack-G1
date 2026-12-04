"""按速度并排播放全身参考和闭环仿真跟踪。"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from preview_slow_walk import ACCENT, BG, INK, encoder, font
from prepare_slow_walk import FPS, poses_of
from prepare_retimed_walk import PHASES


WIDTH, HEIGHT = 1440, 874
PAD, COL, PANEL_H = 16, 460, 372


def main(batch, output):
    report = json.loads((batch / "metrics.json").read_text())
    workspace = Path(__file__).resolve().parents[4]
    model = mujoco.MjModel.from_xml_path(
        str(workspace / "g1_backpack_mjlab/xmls/scene_preview.xml")
    )
    model.vis.global_.offwidth = COL
    model.vis.global_.offheight = PANEL_H
    data = mujoco.MjData(model)
    option = mujoco.MjvOption()
    option.sitegroup[:] = 0
    option.geomgroup[:] = 0
    option.geomgroup[[0, 2]] = 1
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.elevation = -5
    camera.distance = 1.99
    title, subtitle, small = font(29, True), font(22, True), font(17)
    clips = []
    for row in report["runs"]:
        key = row["clip_id"]
        with np.load(batch / "references" / f"{key}.npz") as ref:
            names = ref["joint_names"].tolist()
            reference = poses_of(ref)
            t = ref["source_time_s"]
        with np.load(batch / "tracking" / f"{key}.npz") as track:
            actual = track["poses"][::4]
        w, x, y, z = reference[0, 3:7]
        angle = np.rad2deg(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        clips.append((row, reference, t, actual, angle))
    order = np.r_[np.arange(7), [model.joint(name).qposadr[0] for name in names]]

    with (
        mujoco.Renderer(model, height=PANEL_H, width=COL) as renderer,
        encoder(output, (WIDTH, HEIGHT)) as stream,
    ):
        for start in range(0, len(clips), 3):
            group = clips[start : start + 3]
            for i in range(0, max(len(clip[1]) for clip in group), 2):
                frame = Image.new("RGB", (WIDTH, HEIGHT), BG)
                draw = ImageDraw.Draw(frame)
                draw.text(
                    (PAD, 9), "背包 G1  ·  平地直行参考与闭环跟踪", font=title, fill=INK
                )
                draw.text(
                    (WIDTH - PAD, 17),
                    f"{i / FPS:05.2f} 秒  ·  原速",
                    font=small,
                    fill=ACCENT,
                    anchor="rt",
                )
                for column, (row, reference, t, actual, angle) in enumerate(group):
                    x = PAD + column * (COL + PAD)
                    j = min(i, len(t) - 1)
                    phase = ("站立", "起步", "恒速", "减速", "停步")[
                        np.searchsorted(PHASES[:-1], t[j], side="right")
                    ]
                    target = row["target_m_s"]
                    tracked = row["metrics"].get("tracked_m_s")
                    draw.text(
                        (x + 10, 52),
                        f"目标 {target:.2f} 米/秒",
                        font=subtitle,
                        fill=INK,
                    )
                    draw.text(
                        (x + COL - 12, 57), phase, font=small, fill=ACCENT, anchor="rt"
                    )
                    for y, poses, label in (
                        (89, reference, "生成参考"),
                        (470, actual, "实际跟踪"),
                    ):
                        pose = poses[min(i, len(poses) - 1)]
                        data.qpos[order] = pose
                        mujoco.mj_fwdPosition(model, data)
                        camera.lookat[:] = [pose[0], pose[1], 0.66]
                        camera.azimuth = angle + 112
                        renderer.update_scene(data, camera=camera, scene_option=option)
                        frame.paste(Image.fromarray(renderer.render()), (x, y))
                        draw.rounded_rectangle(
                            (x + 8, y + 8, x + 100, y + 38), radius=4, fill=BG
                        )
                        draw.text((x + 16, y + 10), label, font=small, fill=INK)
                    speed = (
                        f"跟踪恒速均值 {tracked:.3f} 米/秒"
                        if tracked is not None
                        else "跟踪提前结束"
                    )
                    draw.text((x + 10, 845), speed, font=small, fill=ACCENT)
                stream.write(frame.tobytes())
            print(
                f"已渲染 {group[0][0]['target_m_s']:.2f}～{group[-1][0]['target_m_s']:.2f} 米/秒",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.batch, args.output)
