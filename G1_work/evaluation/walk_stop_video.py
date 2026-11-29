"""将同一权重的原生动作回放与已记录的走停轨迹编为带章节的录像。"""

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from deploy.native_actor import NativeMotionController
from deploy.run_motion import Reference, rotation
from evaluation.walk_stop import REFERENCE_SUITE
from training.fs2_capacity import read_checkpoint_metadata
from training.p4_config import make_env_cfg, put_json


def velocity_segment(suite, controller, trace, path, number, title):
    with np.load(trace) as saved:
        states, goals = saved["state"], saved["target"]
    model = controller.model
    data = mujoco.MjData(model)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, suite.WIDTH)
    model.vis.global_.offheight = max(model.vis.global_.offheight, suite.HEIGHT)
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation = 2.3, -7
    forward = rotation(states[0, 3:7])[:, 0]
    camera.azimuth = np.degrees(np.arctan2(forward[1], forward[0])) + 140
    view = mujoco.MjvOption()
    view.sitegroup[:] = 0
    view.geomgroup[3:] = 0
    font = ImageFont.truetype(suite.FONT, 36, index=2)
    with ExitStack() as stack:
        renderer = stack.enter_context(mujoco.Renderer(model, suite.HEIGHT, suite.WIDTH))
        writer = imageio_ffmpeg.write_frames(str(path), (suite.WIDTH, suite.HEIGHT), fps=suite.FPS,
                                            codec="libx264", quality=None, macro_block_size=2,
                                            output_params=["-threads", "2", "-preset", "veryfast", "-crf", "18"])
        writer.send(None)
        stack.callback(writer.close)
        for step in range(0, len(states), 2):
            q = states[step]
            data.qpos[:7], data.qpos[controller.qpos] = q[:7], q[7:36]
            mujoco.mj_forward(model, data)
            camera.lookat[:] = (*q[:2], .65)
            renderer.update_scene(data, camera, scene_option=view)
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, suite.WIDTH, 85), fill="#101a28")
            speed = (rotation(q[3:7]).T @ q[36:39])[0]
            goal = goals[max(step - 1, 0), 0]
            label = f"{number:,} 轮  ·  {title}     {step*.02:.2f} 秒     指令 {goal:.2f} 米/秒    实测 {speed:+.2f} 米/秒"
            draw.text((30, 16), label, font=font, fill="white")
            writer.send(np.asarray(frame))
    return {"segment": path.name, "title": title, "frames_encoded": suite.probe(path)}


def record(checkpoint, evaluation):
    sys.path.insert(0, str(REFERENCE_SUITE))
    import record_native_comparison as suite
    from mjlab.scene import Scene
    from press_buttons import controller_config, fixture_model
    meta = read_checkpoint_metadata(checkpoint)
    number = meta["completed_rounds"]
    folder = evaluation / "segments"
    folder.mkdir(exist_ok=True, parents=True)
    clips = suite.select_clips()
    cfg = make_env_cfg(meta["config"], clips)
    base = Scene(cfg.scene, "cpu").compile()
    suite.nominal_physics(cfg, base)
    config = controller_config(meta, base, clips)
    first = NativeMotionController.from_checkpoint(folder, config, base, checkpoint, meta["config"]["device"])
    segments = []
    for key, title in (("stand", "外部零速站立"), ("repeated", "连续十次起停")):
        segments.append(velocity_segment(suite, first, evaluation / f"original-{key}.npz",
                                         folder / f"{key}.mp4", number, title))
    for clip in clips:
        reference = Reference(folder, clip, meta["layout"])
        model, fixture = fixture_model(cfg, clip, reference, base) if clip["video_id"].startswith("press") else (base, None)
        controller = NativeMotionController(folder, config, model, first.session)
        controller.device = first.device
        path = folder / (clip["video_id"] + ".mp4")
        row = suite.record_clip(model, controller, reference, fixture, clip, number, path)
        segments.append(row | {"segment": path.name})
    suite.VIDEO_ROOT = evaluation
    movie = suite.combine(folder, number, segments)
    put_json(evaluation / "chapters.json", segments)
    return movie


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    record(args.checkpoint.resolve(strict=True), args.evaluation.resolve(strict=True))
