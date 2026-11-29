"""在原生 MuJoCo 控制循环内叠加同帧蓝色参考网格并录像。"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from deploy.bundle import load_scene
from deploy.native_actor import NativeMotionController
from deploy.run_motion import Reference, rotation
from training.p4_config import ROOT, put_json


def add_reference_geometries(model, data, options, perturb, scene):
    first = scene.ngeom
    mujoco.mjv_addGeoms(model, data, options, perturb, mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
    if scene.ngeom <= first:
        raise RuntimeError("参考姿态没有可见机器人网格")
    for geom in scene.geoms[first:scene.ngeom]:
        geom.matid = geom.texid = -1
        geom.rgba[:] = [0.06, 0.52, 1.0, 0.46]
        geom.emission, geom.specular, geom.reflectance = 0.16, 0.12, 0
        geom.castshadow = 0


class Overlay:
    def __init__(self, model, reference, path, title, layout, stack, *, size=(768, 864), follow=False):
        self.model, self.reference = model, reference
        self.width, self.height = size
        self.follow = follow
        self.ui_scale = self.height / 864
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, self.width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, self.height)
        self.ghost = mujoco.MjData(model)
        self.options = mujoco.MjvOption()
        self.options.sitegroup[:] = 0
        self.perturb = mujoco.MjvPerturb()
        self.renderer = stack.enter_context(mujoco.Renderer(model, height=self.height, width=self.width))
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = (*reference.pose[0, :2], 0.76)
        self.camera.distance, self.camera.elevation = 2.17, -7
        self.wrists = [model.body(f"robot/{side}_wrist_yaw_link").id for side in ("left", "right")]
        hands = []
        for pose in reference.pose:
            self.ghost.qpos[:] = pose
            mujoco.mj_kinematics(model, self.ghost)
            hands.append((self.ghost.xpos[self.wrists] - pose[:3]) @ rotation(pose[3:7]))
        excursion = np.linalg.norm(np.asarray(hands) - hands[0], axis=2)
        self.peak, side = np.unravel_index(excursion.argmax(), excursion.shape)
        self.wrist = self.wrists[side]
        self.active = ("左", "右")[side]
        forward = rotation(reference.pose[0, 3:7])[:, 0]
        yaw = np.rad2deg(np.arctan2(forward[1], forward[0]))
        self.camera.azimuth = yaw + 180 + (40 if side == 0 else -40)
        self.title = title
        self.font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
                                       round(22 * self.ui_scale), index=2)
        self.small = self.font.font_variant(size=round(19 * self.ui_scale))
        self.dt = layout["policy_dt_s"]
        self.writer = imageio_ffmpeg.write_frames(
            str(path), size, fps=25, codec="libx264", quality=8, macro_block_size=2,
            output_params=["-threads", "2", "-preset", "veryfast", "-movflags", "+faststart"])
        self.writer.send(None)
        stack.callback(self.writer.close)
        self.actions, self.video_steps, self.reference_frames, self.wrist_errors = [], [], [], []

    def capture(self, data, step, reference_frame, action, flags):
        self.reference_frames.append(reference_frame)
        if action is not None:
            self.actions.append(action.copy())
        self.ghost.qpos[:] = self.reference.pose[reference_frame]
        mujoco.mj_forward(self.model, self.ghost)
        wrist_error = np.linalg.norm(data.xpos[self.wrist] - self.ghost.xpos[self.wrist])
        self.wrist_errors.append(wrist_error)
        if step % 2 and not any(flags.values()):
            return
        if self.follow:
            actual, target = data.qpos[:2], self.ghost.qpos[:2]
            self.camera.lookat[:2] = (actual + target) / 2
            self.camera.distance = 2.17 + 0.65 * np.linalg.norm(actual - target)
        self.renderer.update_scene(data, self.camera, scene_option=self.options)
        add_reference_geometries(self.model, self.ghost, self.options, self.perturb, self.renderer.scene)
        image = Image.fromarray(self.renderer.render())
        draw = ImageDraw.Draw(image, "RGBA")
        def px(value):
            return round(value * self.ui_scale)

        right = self.width - px(21)
        footer = self.height - px(45)
        draw.rectangle((0, 0, self.width - 1, px(49)), fill=(13, 23, 35, 215))
        draw.text((px(18), px(7)), self.title, font=self.font, fill="white")
        draw.text((right, px(10)), f"{step*self.dt:.2f} 秒", font=self.small, anchor="rt", fill="white")
        draw.rectangle((0, footer, self.width - 1, self.height - 1), fill=(13, 23, 35, 215))
        draw.ellipse((px(20), footer + px(16), px(32), footer + px(28)), fill=(219, 221, 225))
        draw.text((px(42), footer + px(6)), "实测机器人", font=self.small, fill="white")
        draw.ellipse((px(182), footer + px(16), px(194), footer + px(28)), fill=(53, 162, 255))
        draw.text((px(204), footer + px(6)), "参考姿态", font=self.small, fill="white")
        draw.text((right, footer + px(12)), f"{self.active}手腕偏差  {100*wrist_error:.1f} 厘米",
                  font=self.small, fill="white", anchor="rt")
        self.writer.send(np.asarray(image))
        self.video_steps.append(step)


def record(run, manifest, output, *, size=(768, 864), follow=False):
    run, output = run.resolve(), output.resolve()
    checkpoint = Path(json.loads((run / "selection.json").read_text())["selected"])
    scene = ROOT / "artifacts/p7-backpack-iter-002048-aligned"
    config = json.loads((scene / "deploy_config.json").read_text())
    clips = json.loads(manifest.read_text())
    assert clips["seed"] == config["protocol"]["seed"]
    model = load_scene(scene, config)
    controller = NativeMotionController.from_checkpoint(scene, config, model, checkpoint, "cuda:0")
    output.mkdir(exist_ok=True, parents=True)
    if any(output.iterdir()):
        raise FileExistsError(f"录制目录应为空：{output}")
    videos = []
    for item in clips["clips"]:
        stem = Path(item["member_path"]).stem
        path = output / (stem + ".mp4")
        clip = dict(clip_id=item["stable_id"], split=item["split"], category=item["category"],
                    frames=item["output_frames"], file=str((ROOT / item["output_path"]).resolve(strict=True)))
        reference = Reference(scene, clip, config["layout"])
        config["protocol"]["episode_limit_s"] = (clip["frames"] + 50) * config["layout"]["policy_dt_s"]
        action_name = item.get("title", "高位正向按键")
        title = f"{item['actor_uid']}   {'镜像' if item['is_mirror'] else '原始'}  ·  {action_name}"
        with ExitStack() as stack:
            video = Overlay(model, reference, path, title, config["layout"], stack, size=size, follow=follow)
            result, poses = controller.episode(reference, clip, on_state=video.capture)
        assert len(poses) == len(video.reference_frames) == result["steps"] + 1
        assert video.video_steps[-1] == result["steps"]
        np.savez_compressed(path.with_suffix(".npz"), actual_qpos=poses,
                            reference_qpos=reference.pose[video.reference_frames],
                            reference_frames=video.reference_frames, video_steps=video.video_steps,
                            actions=video.actions, wrist_world_error_m=video.wrist_errors)
        peak = int(video.peak)
        peak_error = video.wrist_errors[video.reference_frames.index(peak)] if peak in video.reference_frames else None
        row = dict(video=str(path), trajectory=str(path.with_suffix(".npz")), actor_uid=item["actor_uid"],
                   is_mirror=item["is_mirror"], source_reference=clip["file"], actor=str(checkpoint / "actor.pt"),
                   frames_encoded=len(video.video_steps), active_wrist=video.active,
                   reference_reach_peak_frame=peak, reference_peak_wrist_error_m=peak_error,
                   action_family=item.get("action_family"), title=action_name, camera_azimuth=video.camera.azimuth,
                   **result)
        put_json(path.with_suffix(".json"), row)
        videos.append(row)
        print(stem, result["steps"], result["termination"], flush=True)
    put_json(output / "report.json", dict(physics="native MuJoCo", mujoco_version=mujoco.__version__,
             inference="PyTorch cuda:0", checkpoint=str(checkpoint), fixed_io=controller.parity,
             native_scene=str(scene / "scene/scene.xml"), seed=clips["seed"], control_dt=config["layout"]["policy_dt_s"],
             physics_dt=model.opt.timestep, video_size=list(size), video_fps=25,
             camera="follows the actual and reference midpoint" if follow else "fixed world frame",
             videos=videos))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "manifest", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--1080p", dest="full_hd", action="store_true", help="以 1920×1080 录制并跟随双模型")
    args = parser.parse_args()
    record(args.run, args.manifest, args.output,
           size=(1920, 1080) if args.full_hd else (768, 864), follow=args.full_hd)
