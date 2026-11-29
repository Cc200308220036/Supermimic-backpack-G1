"""在原生 MuJoCo 窗口实时执行本地权重，并叠加蓝色参考姿态。"""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import enumerate as list_threads
from time import monotonic

import mujoco
import mujoco.viewer
import numpy as np

from data_tools.fs2_motions import records
from deploy.bundle import load_scene
from deploy.native_actor import NativeMotionController
from deploy.record_native_overlay import add_reference_geometries
from deploy.run_motion import Reference, rotation
from training.p4_config import ROOT


class ChangeClip(Exception):
    def __init__(self, index):
        self.index = index


def load_clips(path, seed):
    if path.suffix == ".jsonl" and path.is_file():
        return [{
            "clip_id": item["clip_id"],
            "name": Path(item["clip_id"]).stem,
            "title": item["category"],
            "split": "train",
            "category": item["category"],
            "frames": item["frames"],
            "file": ROOT / item["path"],
        } for item in records(path)]

    manifests = sorted(path.glob("*.json")) if path.is_dir() else [path]
    entries = []
    for manifest in manifests:
        payload = json.loads(manifest.read_text())
        if payload["seed"] != seed:
            raise ValueError(f"参考清单与场景种子不同，清单路径 {manifest}")
        for item in payload["clips"]:
            entries.append({
                "clip_id": item["stable_id"],
                "name": Path(item["member_path"]).stem,
                "title": item.get("title", item["action_family"]),
                "split": item["split"],
                "category": item["category"],
                "frames": item["output_frames"],
                "file": ROOT / item["output_path"],
            })
    return entries


@contextmanager
def live_window(model, display, key_callback):
    existing_threads = set(list_threads())
    viewer = mujoco.viewer.launch_passive(model, display, key_callback=key_callback,
                                          show_left_ui=False, show_right_ui=False)
    render_threads = set(list_threads()) - existing_threads
    try:
        yield viewer
    finally:
        if viewer.is_running():
            viewer.close()
        # MuJoCo marks the window closed before its rendering thread finishes.
        for thread in render_threads:
            if thread.daemon:
                thread.join()


def play(controller, scene, config, clips, start):
    model = controller.model
    display = mujoco.MjData(model)
    ghost = mujoco.MjData(model)
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    perturb = mujoco.MjvPerturb()
    keys = SimpleQueue()
    index = start
    dt = config["layout"]["policy_dt_s"]

    with live_window(model, display, keys.put) as viewer:
        print("N 下一段，P 上一段，R 重播，空格暂停或继续。灰白为仿真执行，蓝色虚影为参考。", flush=True)
        paused = False

        def wait_for_key(seconds=None):
            nonlocal paused
            deadline = None if seconds is None else monotonic() + seconds
            while viewer.is_running():
                timeout = 0.05
                if deadline is not None and not paused:
                    timeout = min(timeout, max(0.0, deadline - monotonic()))
                try:
                    key = keys.get(timeout=timeout)
                except Empty:
                    if deadline is not None and not paused and monotonic() >= deadline:
                        return
                    continue
                if key == ord(" "):
                    paused = not paused
                elif key == ord("N"):
                    raise ChangeClip((index + 1) % len(clips))
                elif key == ord("P"):
                    raise ChangeClip((index - 1) % len(clips))
                elif key == ord("R"):
                    raise ChangeClip(index)
            raise ChangeClip(None)

        while index is not None and viewer.is_running():
            clip = clips[index]
            reference = Reference(scene, clip, config["layout"])
            config["protocol"]["episode_limit_s"] = (clip["frames"] + 50) * dt
            paused = False
            heading = rotation(reference.pose[0, 3:7])[:, 0]
            with viewer.lock():
                viewer.cam.azimuth = float(np.degrees(np.arctan2(heading[1], heading[0]))) + 140
                viewer.cam.elevation = -7
                viewer.cam.distance = 2.8
                viewer.cam.lookat[2] = 0.76
            print(f"{index + 1}/{len(clips)}  {clip['title']}  {clip['name']}", flush=True)
            tick = monotonic()

            def show(data, step, reference_frame, _action, _flags):
                nonlocal tick
                if not viewer.is_running():
                    raise ChangeClip(None)
                ghost.qpos[:] = reference.pose[reference_frame]
                mujoco.mj_kinematics(model, ghost)
                with viewer.lock():
                    display.qpos[:] = data.qpos
                    display.qvel[:] = data.qvel
                    display.time = data.time
                    mujoco.mj_forward(model, display)
                    viewer.cam.lookat[:2] = (data.qpos[:2] + ghost.qpos[:2]) / 2
                    viewer.user_scn.ngeom = 0
                    add_reference_geometries(model, ghost, options, perturb, viewer.user_scn)
                viewer.set_texts((None, None, f"{index + 1}/{len(clips)}  {clip['name']}",
                                  f"{step * dt:.2f} s"))
                viewer.sync()
                wait_for_key(max(0.0, tick + dt - monotonic()))
                tick = monotonic()

            try:
                result, _ = controller.episode(reference, clip, on_state=show)
                status = "参考动作播完" if result["complete"] else f"仿真提前结束（{result['termination']}）"
                print(f"{status}，执行 {result['steps']}/{clip['frames']} 步。"
                      "按 N 切换下一段，按 R 重播。", flush=True)
                wait_for_key()
            except ChangeClip as change:
                index = change.index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path, help="评测生成的 selection.json")
    parser.add_argument("manifest", type=Path, help="训练动作清单或评测参考清单")
    parser.add_argument("--search", default="", help="按动作名或类别筛选，多个词同时匹配")
    parser.add_argument("--list", action="store_true", help="列出匹配片段和编号")
    parser.add_argument("--clip", help="从指定片段名或列表编号开始播放")
    args = parser.parse_args()
    scene = ROOT / "artifacts/p7-backpack-iter-002048-aligned"
    config = json.loads((scene / "deploy_config.json").read_text())
    clips = load_clips(args.manifest, config["protocol"]["seed"])
    words = args.search.casefold().split()
    if words:
        clips = [clip for clip in clips if all(word in f"{clip['name']} {clip['category']}".casefold()
                                              for word in words)]
    if not clips:
        parser.error(f"当前清单和关键词没有匹配到动作：{args.manifest} {args.search}")
    if args.list:
        for number, clip in enumerate(clips, 1):
            print(f"{number:5}  {clip['name']}  [{clip['category']}]")
        return

    start = 0
    if args.clip is not None:
        if args.clip.isdecimal():
            start = int(args.clip) - 1
            if not 0 <= start < len(clips):
                parser.error(f"片段编号范围为 1 到 {len(clips)}")
        else:
            matches = [index for index, clip in enumerate(clips) if clip["name"] == args.clip]
            if len(matches) != 1:
                parser.error(f"动作名匹配到 {len(matches)} 段，请用 --list 查看并按编号选择")
            start = matches[0]
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        parser.error("请在带图形会话的桌面终端运行")
    selected = Path(json.loads(args.selection.read_text())["selected"])
    model = load_scene(scene, config)
    controller = NativeMotionController.from_checkpoint(scene, config, model, selected, "cuda:0")
    play(controller, scene, config, clips, start)


if __name__ == "__main__":
    main()
