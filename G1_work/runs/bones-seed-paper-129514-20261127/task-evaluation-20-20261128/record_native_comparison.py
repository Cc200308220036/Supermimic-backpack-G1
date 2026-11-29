"""Record matched clips from two policies in native MuJoCo with a reference overlay."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
import mujoco
from mjlab.scene import Scene
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
import torch

from deploy.native_actor import NativeMotionController
from deploy.record_native_overlay import add_reference_geometries
from deploy.run_motion import Reference, rotation
from evaluate import DATA, OUTPUT, TRAIN
from press_buttons import TRIGGER, controller_config, fixture_model, measure
from training.fs2_capacity import read_checkpoint_metadata
from training.p4_config import ROOT, make_env_cfg, put_json


VIDEO_ROOT = OUTPUT / "native-videos-full-reference"
WIDTH, HEIGHT, FPS = 1920, 1080, 25
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
HEADER, FOOTER = 91, HEIGHT - 72
PLAN = (
    ("walk-start", "步行起步", "walk_forward_start_001__A021"),
    ("walk-straight", "持续直行", "walk_forward_loop_001__A021"),
    ("walk-stop", "步行减速站稳", "walk_forward_stop_001__A021"),
    ("run-start", "慢跑起步", "jog_forward_start_001__A021"),
    ("run-straight", "持续慢跑", "jog_forward_loop_001__A021"),
    ("run-stop", "慢跑减速站稳", "jog_forward_stop_001__A021"),
    ("shift-one", "站姿换重心 · 原始动作", "idle_to_idle_right_002__A068"),
    ("shift-other", "站姿换重心 · 镜像动作", "idle_to_idle_right_002__A068_M"),
    ("press-standing", "站姿按键", "neutral_button press_001__A544"),
    ("press-high", "高位按键", "high_button_push_001__A481_M"),
    ("press-low", "中低位按键", "mid_button_under_push_001__A481_M"),
    ("press-after-walk", "走到按钮前，停步按键", "street_waiting_at_crossroad_button_press_sequence_002__A427"),
)


def source_stem(clip):
    return Path(clip["clip_id"].split(":")[-1]).stem


def select_clips():
    clips = json.loads((OUTPUT / "tracking/clips.json").read_text())
    by_stem = {source_stem(clip): clip for clip in clips}
    added = PLAN[1][2]
    with (DATA / "motions.jsonl").open() as stream:
        by_stem[added] = next(clip for clip in map(json.loads, stream) if source_stem(clip) == added)
    selected = []
    for identifier, title, stem in PLAN:
        clip = by_stem[stem]
        path = (ROOT / clip["path"]).resolve(strict=True)
        selected.append(dict(clip, video_id=identifier, title=title, file=str(path),
                             split=clip.get("split", "training"), path=str(path)))
    assert len({clip["clip_id"] for clip in selected}) == len(PLAN)
    return selected


def nominal_physics(cfg, model):
    cfg.sim.mujoco.apply(model)
    for number in range(model.ngeom):
        if model.geom(number).name.startswith(("robot/left_foot", "robot/right_foot")):
            model.geom_friction[number, 0] = 1.0


class OverlayRecorder:
    def __init__(self, model, reference, clip, fixture, path, round_number, stack):
        self.model = model
        self.reference = reference
        self.clip = clip
        self.fixture = fixture
        self.rollout_step = -1
        self.video_steps = []
        self.visible_reference_geoms = 0
        self.reference_bounds = []
        self.ghost = mujoco.MjData(model)
        self.view = mujoco.MjvOption()
        self.view.sitegroup[:] = 0
        self.view.geomgroup[3:] = 0
        robot_root = model.body("robot/pelvis").id
        self.robot_geoms = {
            geom for geom in range(model.ngeom)
            if self.view.geomgroup[model.geom_group[geom]]
            and model.body_rootid[model.geom_bodyid[geom]] == robot_root
        }
        self.perturb = mujoco.MjvPerturb()
        self.camera = mujoco.MjvCamera()
        self.camera.elevation = -7
        forward = rotation(reference.pose[0, 3:7])[:, 0]
        yaw = np.degrees(np.arctan2(forward[1], forward[0]))
        side = 1 if fixture is None or fixture["hand"] == "right" else -1
        self.camera.azimuth = yaw + 180.0 - 40.0 * side
        if fixture is not None:
            model.geom_rgba[fixture["pad_index"]] = [0.98, 0.32, 0.12, 1.0]
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH)
        model.vis.global_.offheight = max(model.vis.global_.offheight, HEIGHT)
        self.renderer = stack.enter_context(mujoco.Renderer(model, height=HEIGHT, width=WIDTH))
        self.writer = imageio_ffmpeg.write_frames(
            str(path), (WIDTH, HEIGHT), fps=FPS, codec="libx264", quality=None,
            macro_block_size=2, output_params=["-threads", "2", "-preset", "veryfast", "-crf", "18"],
        )
        self.writer.send(None)
        stack.callback(self.writer.close)
        self.font = ImageFont.truetype(FONT, 42, index=2)
        self.small = ImageFont.truetype(FONT, 26, index=2)
        self.heading = f"{round_number:,} 轮   ·   {clip['title']}"

    def capture(self, body, step, reference_frame, _action, flags):
        assert step == self.rollout_step + 1
        self.rollout_step = step
        if step % 2 and not any(flags.values()):
            return
        self.ghost.qpos[:36] = self.reference.pose[reference_frame]
        mujoco.mj_forward(self.model, self.ghost)
        actual, reference = body.qpos[:2], self.ghost.qpos[:2]
        center = (actual + reference) / 2
        distance = 2.30 + 0.65 * np.linalg.norm(actual - reference)
        if self.fixture is not None:
            fixture_xy = np.asarray(self.fixture["face_center_m"][:2])
            if np.linalg.norm(fixture_xy - center) < 1.0:
                center = (5 * center + fixture_xy) / 6
        self.camera.lookat[:] = (*center, 0.65)
        for margin in (1.0, 1.12, 1.27, 1.44):
            self.camera.distance = distance * margin
            self.renderer.update_scene(body, self.camera, scene_option=self.view)
            image = Image.fromarray(self.renderer.render())
            image, bounds = self.composite_reference(image)
            left, top, right, bottom = bounds
            if 16 < left and HEADER + 5 < top and right < WIDTH - 16 and bottom < FOOTER - 5:
                break
        else:
            raise RuntimeError(f"Reference silhouette outside video area at frame {reference_frame}")
        self.reference_bounds.append(bounds)
        self.label(image, step, reference_frame, body)
        self.writer.send(np.asarray(image))
        self.video_steps.append(step)

    def composite_reference(self, actual):
        # A separate render preserves the entire reference silhouette at the same pose and camera.
        self.renderer.update_scene(self.ghost, self.camera, scene_option=self.view)
        scene = self.renderer.scene
        flags = scene.flags.copy()
        scene.ngeom = 0
        for flag in (mujoco.mjtRndFlag.mjRND_SKYBOX, mujoco.mjtRndFlag.mjRND_SHADOW,
                     mujoco.mjtRndFlag.mjRND_REFLECTION):
            scene.flags[flag] = 0
        add_reference_geometries(self.model, self.ghost, self.view, self.perturb, scene)
        visible = set()
        for number in range(scene.ngeom):
            geom = scene.geoms[number]
            is_robot_mesh = (geom.objtype == mujoco.mjtObj.mjOBJ_GEOM
                             and geom.objid in self.robot_geoms)
            geom.rgba[3] = float(is_robot_mesh)
            if is_robot_mesh:
                visible.add(geom.objid)
        assert visible == self.robot_geoms
        self.visible_reference_geoms = len(visible)
        reference = Image.fromarray(self.renderer.render())
        scene.flags[:] = flags
        mask = reference.getchannel("B").point([0] * 4 + [255] * 252)
        bounds = mask.getbbox()
        assert bounds is not None
        actual.paste(Image.blend(actual, reference, 0.47), mask=mask)
        border = ImageChops.subtract(mask, mask.filter(ImageFilter.MinFilter(3)))
        actual.paste("#33aaff", mask=border.point([0] * 255 + [206]))
        return actual, bounds

    def label(self, image, step, reference_frame, body):
        draw = ImageDraw.Draw(image, "RGBA")
        footer = FOOTER
        band = (14, 24, 36, 225)
        draw.rectangle((0, 0, WIDTH - 1, HEADER), fill=band)
        draw.text((32, 13), self.heading, font=self.font, fill="#ffffff")
        draw.text((WIDTH - 34, 27), f"原生 MuJoCo   {step * .02:.2f} 秒", font=self.small,
                  fill="#e1ebf4", anchor="rt")
        draw.rectangle((0, footer, WIDTH - 1, HEIGHT - 1), fill=band)
        for x, color, text in [(32, "#dadde3", "实际机器人"), (240, "#359fff", "参考姿态")]:
            draw.ellipse((x, footer + 25, x + 17, footer + 42), fill=color)
            draw.text((x + 30, footer + 13), text, font=self.small, fill="#ffffff")
        elapsed = f"参考帧 {reference_frame + 1:,} / {self.clip['frames']:,}"
        if self.fixture is not None:
            travel = max(0.0, float(body.qpos[self.fixture["slider_index"]]))
            depth = f"按钮行程 {travel * 1000:.1f} 毫米"
            draw.text((480, footer + 13), depth, font=self.small,
                      fill="#ffb378" if travel >= TRIGGER else "#ffffff")
        draw.text((WIDTH - 34, footer + 16), elapsed, font=self.small, fill="#e1ebf4", anchor="rt")


def probe(path):
    output = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,avg_frame_rate,nb_frames",
        "-of", "json", str(path),
    ], text=True)
    info, = json.loads(output)["streams"]
    assert (info["codec_name"], info["width"], info["height"], info["avg_frame_rate"]) == (
        "h264", WIDTH, HEIGHT, f"{FPS}/1",
    )
    return int(info["nb_frames"])


def record_clip(model, controller, reference, fixture, clip, number, path):
    temporary = path.with_name(path.stem + ".part.mp4")
    with ExitStack() as stack:
        overlay = OverlayRecorder(model, reference, clip, fixture, temporary, number, stack)
        if fixture is None:
            result, _ = controller.episode(reference, clip, on_state=overlay.capture)
            result = {key: result[key] for key in ("steps", "complete", "termination")}
        else:
            result = measure(controller, reference, clip, fixture, on_state=overlay.capture)
    assert overlay.rollout_step == overlay.video_steps[-1] == result["steps"]
    assert probe(temporary) == len(overlay.video_steps)
    temporary.replace(path)
    return dict(result, title=clip["title"], clip_id=clip["clip_id"],
                reference=clip["file"], fixture=fixture, frames_encoded=len(overlay.video_steps),
                rendered_robot_ghost_geometries=overlay.visible_reference_geoms,
                reference_bounds_px=[int(min(v[i] for v in overlay.reference_bounds)) if i < 2
                                     else int(max(v[i] for v in overlay.reference_bounds))
                                     for i in range(4)])


def combine(folder, round_number, segments):
    playlist = folder / "segments.txt"
    playlist.write_text("".join(f'file {row["segment"]}\n' for row in segments))
    chapters = folder / "chapters.txt"
    meta = [";FFMETADATA1", f"title=背包 G1 原生 MuJoCo · {round_number:,} 轮"]
    start = 0
    for row in segments:
        end = start + row["frames_encoded"]
        meta.extend(("[CHAPTER]", f"TIMEBASE=1/{FPS}", f"START={start}", f"END={end}", f'title={row["title"]}'))
        row["video_start_s"] = start / FPS
        row["video_end_s"] = end / FPS
        start = end
    chapters.write_text("\n".join(meta) + "\n")
    movie = VIDEO_ROOT / f"round-{round_number:06d}.mp4"
    temporary = movie.with_name(movie.stem + ".part.mp4")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", str(playlist), "-i", str(chapters), "-map", "0:v:0",
                    "-map_metadata", "1", "-map_chapters", "1", "-c", "copy", "-movflags",
                    "+faststart", str(temporary)], check=True)
    assert probe(temporary) == start
    temporary.replace(movie)
    return movie


def record(round_number):
    torch.set_num_threads(2)
    checkpoint = TRAIN / f"checkpoints/iter-{round_number-1:06d}"
    folder = VIDEO_ROOT / f"round-{round_number:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    metadata = read_checkpoint_metadata(checkpoint)
    assert metadata["completed_rounds"] == round_number
    selected = select_clips()
    cfg = make_env_cfg(metadata["config"], selected)
    base = Scene(cfg.scene, "cpu").compile()
    nominal_physics(cfg, base)
    config = controller_config(metadata, base, selected)
    first = NativeMotionController.from_checkpoint(
        folder, config, base, checkpoint, metadata["config"]["device"]
    )
    reports = []
    for index, clip in enumerate(selected, 1):
        path = folder / f'{index:02d}-{clip["video_id"]}.mp4'
        saved = path.with_suffix(".json")
        if path.is_file() and saved.is_file():
            report = json.loads(saved.read_text())
            assert report["clip_id"] == clip["clip_id"] and probe(path) == report["frames_encoded"]
        else:
            reference = Reference(folder, clip, metadata["layout"])
            if clip["video_id"].startswith("press"):
                model, fixture = fixture_model(cfg, clip, reference, base)
            else:
                model, fixture = base, None
            controller = NativeMotionController(folder, config, model, first.session)
            controller.device = first.device
            report = record_clip(model, controller, reference, fixture, clip, round_number, path)
            report["segment"] = path.name
            put_json(saved, report)
        reports.append(report)
        print(f'{round_number} {index}/{len(selected)} {clip["video_id"]} '
              f'frames={report["frames_encoded"]} {report["termination"]}', flush=True)
    movie = combine(folder, round_number, reports)
    put_json(VIDEO_ROOT / f"round-{round_number:06d}.json", {
        "video": str(movie), "duration_s": probe(movie) / FPS, "clips": reports,
        "actor_path": str(checkpoint / "actor.pt"), "fixed_input_verification": first.parity,
        "physics": "native MuJoCo", "mujoco_version": mujoco.__version__,
        "physics_step_s": 0.005, "control_step_s": 0.02, "fps": FPS,
        "renderer": "MuJoCo EGL",
        "reference_overlay": "independent blue full-body render, same frame, camera and world coordinates",
    })
    print(movie, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("round", type=int, choices=(32_000, 320_000))
    record(parser.parse_args().round)
