"""在 MuJoCo 中逐帧叠放实测 G1 姿态和视觉修正后的按键参考。"""

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory, TemporaryFile
from time import monotonic, sleep

import mujoco
import numpy as np


HERE = Path(__file__).resolve().parent
SCENE = HERE.parent / "g1_backpack_mjlab/xmls/scene_preview.xml"
DEFAULT_ROBOT = "jeir@192.168.123.88"
PLAY = "原速执行动作"
BLUE = (0.16, 0.55, 1.0, 0.45)
ORANGE = (1.0, 0.60, 0.18, 1.0)
GREEN = (0.25, 1.0, 0.48, 1.0)
PURPLE = (0.85, 0.38, 1.0, 1.0)

REMOTE_READ = """cd /home/jeir/chenyiwei/Supermimic_ws/Harness-button/runs || exit 1
run=$(ls -td middle-remote-*/ | while IFS= read -r entry; do
    if [ -f "${entry}summary.json" ] && [ -s "${entry}driven_joints.jsonl" ]; then
        printf '%s' "$entry"
        break
    fi
done)
if [ -z "$run" ]; then
    printf '%s\n' '没有找到已结束且带关节反馈的按键运行' >&2
    exit 1
fi
set -- "${run}live_targets.jsonl" "${run}driven_joints.jsonl"
for reference in "${run}"reference-*.npz; do
    if [ -f "$reference" ]; then
        set -- "$@" "$reference"
    fi
done
tar -czf - -- "$@"
"""


@dataclass
class Recording:
    name: str
    action: int
    joints: tuple
    times: np.ndarray
    steps: np.ndarray
    actual_q: np.ndarray
    actual_quat: np.ndarray
    reference_q: np.ndarray
    reference_rotation: np.ndarray
    target: np.ndarray
    yaw: float
    rebuilt: bool


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def load_recording(run, action=None):
    traces = []
    playing = False
    for row in rows(run / "driven_joints.jsonl"):
        if row["phase"] == PLAY:
            if not playing:
                traces.append([])
            traces[-1].append(row)
            playing = True
        else:
            playing = False
    if not traces:
        raise ValueError("这次运行没有按键执行阶段的关节反馈")
    action = len(traces) if action is None else action
    if not 1 <= action <= len(traces):
        raise ValueError(f"这次运行共有 {len(traces)} 次按键动作")
    trace = traces[action - 1]
    references = {row["action_number"]: row
                  for row in rows(run / "live_targets.jsonl") if row["event"] == "armed"}
    armed = references.get(action, {})
    name = armed.get("reference_file")
    if not name or Path(name).name != name:
        raise ValueError(f"{run.name} 第 {action} 次动作缺少保存的修正参考")

    ticks = np.array([row["time_ns"] for row in trace], dtype=np.int64)
    steps = np.array([row["step"] for row in trace], dtype=np.int64)
    actual_q = np.array([np.asarray(row["state"])[:, 0] for row in trace])
    quaternions = np.array([row["quaternion_wxyz"] for row in trace])
    with np.load(run / name, allow_pickle=False) as ref:
        joints = tuple(map(str, ref["joint_names"]))
        q = ref["joint_position_rad"]
        rotation = ref["pelvis_rotation"]
        target = ref["target_xyz"]
        yaw = float(ref["anchor_yaw_deg"])
        rebuilt = bool(ref["reconstructed"]) if "reconstructed" in ref else False
        if "right_arm_press" in armed.get("aim", {}) and not bool(ref.get("right_arm_recomputed", False)):
            raise ValueError(f"{run.name} 第 {action} 次动作的快照需要补齐右臂重算轨迹")

    if (len(joints) != 29 or len(set(joints)) != 29 or q.ndim != 2 or q.shape[1] != len(joints)
            or actual_q.shape != (len(ticks), len(joints)) or quaternions.shape != (len(ticks), 4)
            or rotation.shape != (len(q), 3, 3) or target.shape != (3,)
            or not all(np.isfinite(array).all() for array in (q, rotation, actual_q, quaternions, target, yaw))
            or np.any(np.linalg.norm(quaternions, axis=1) < 1e-8)):
        raise ValueError("参考或实测姿态的数组形状或数值异常")
    if (steps[0] != 0 or steps[-1] >= len(q) or np.any(np.diff(ticks) <= 0)
            or np.any((np.diff(steps) < 0) | (np.diff(steps) > 1))):
        raise ValueError("控制周期时间或参考帧号不连续")
    return Recording(run.name, action, joints, (ticks - ticks[0]) / 1e9, steps, actual_q,
                     quaternions, q[steps], rotation[steps], target, yaw, rebuilt)


def load_robot(host, action):
    with TemporaryFile() as archive, TemporaryDirectory(prefix="g1-tracking-") as folder:
        subprocess.run(["ssh", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=8", "--", host,
                        "sh -c " + shlex.quote(REMOTE_READ)], stdout=archive, check=True)
        archive.seek(0)
        with tarfile.open(fileobj=archive, mode="r:gz") as files:
            members = []
            run = None
            for item in files:
                path = Path(item.name)
                if len(path.parts) != 2 or not item.isfile():
                    continue
                if path.name in ("live_targets.jsonl", "driven_joints.jsonl") or (
                        path.name.startswith("reference-") and path.suffix == ".npz"):
                    if run is not None and run != path.parent:
                        raise ValueError("真机返回了多个运行目录")
                    run = path.parent
                    members.append(item)
            if run is None:
                raise ValueError("真机返回的运行目录缺少回放文件")
            files.extractall(folder, members=members, filter="data")
        return load_recording(Path(folder) / run, action)


class ReplayScene:
    def __init__(self, recording, tcp_offset_mm=None):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.actual = mujoco.MjData(self.model)
        self.reference = mujoco.MjData(self.model)
        wrist = self.model.joint("right_wrist_yaw_joint")
        self.wrist_joint = wrist.id
        self.wrist_body = wrist.bodyid.item()
        if tcp_offset_mm is None:
            fingertip = self.model.site("right_middle_fingertip")
            self.tcp_offset = fingertip.pos - wrist.pos
        else:
            self.tcp_offset = np.asarray(tcp_offset_mm, dtype=float) / 1000
            if not np.isfinite(self.tcp_offset).all():
                raise ValueError("TCP 偏移的三个坐标须为有限数值")
        self.addresses = [self.model.joint(name).qposadr.item() for name in recording.joints]
        self.feet = [self.model.site(f"{side}_foot").id for side in ("left", "right")]
        self.soles = [i for i in range(self.model.ngeom) if "_foot" in self.model.geom(i).name]
        self.radius, self.half_length = self.model.geom_size[self.soles, :2].T
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3:] = 0
        self.options.sitegroup[:] = 0
        self.perturbation = mujoco.MjvPerturb()
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = (0.22, 0, 0.83)
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 69, -10, 2.55
        self.recording = recording
        angle = math.radians(recording.yaw) / 2
        self.from_world = np.array([math.cos(angle), 0, 0, -math.sin(angle)])
        self.errors = np.rad2deg(np.abs(recording.actual_q - recording.reference_q))
        self.show_reference = True

    def _pose(self, data, angles, orientation):
        data.qpos[:3] = 0
        data.qpos[self.addresses] = angles
        mujoco.mju_mulQuat(data.qpos[3:7], self.from_world, orientation / np.linalg.norm(orientation))
        mujoco.mj_kinematics(self.model, data)
        # 以双足中点和最低脚底重建根节点的平移，保留实测关节角和骨盆朝向。
        data.qpos[:2] = -data.site_xpos[self.feet, :2].mean(axis=0)
        bottom = (data.geom_xpos[self.soles, 2] - self.radius
                  - np.abs(data.geom_xmat[self.soles, 8]) * self.half_length)
        data.qpos[2] = -bottom.min()
        mujoco.mj_forward(self.model, data)

    def set_frame(self, index):
        rec = self.recording
        self.actual.time = rec.times[index]
        self._pose(self.actual, rec.actual_q[index], rec.actual_quat[index])
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, rec.reference_rotation[index].ravel())
        self._pose(self.reference, rec.reference_q[index], quat)

    @property
    def tcp_position(self):
        wrist_rotation = self.actual.xmat[self.wrist_body].reshape(3, 3)
        return self.actual.xanchor[self.wrist_joint] + wrist_rotation @ self.tcp_offset

    @property
    def tcp_error_mm(self):
        return (self.tcp_position - self.recording.target) * 1000

    def add_overlay(self, scene, camera=None):
        if camera is not None:
            mujoco.mjv_updateCamera(self.model, self.actual, camera, scene)
        if self.show_reference:
            start = scene.ngeom
            mujoco.mjv_addGeoms(self.model, self.reference, self.options, self.perturbation,
                                mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
            for index in range(start, scene.ngeom):
                geom = scene.geoms[index]
                geom.matid = -1
                geom.rgba[:] = BLUE
        points = np.stack((self.actual.xanchor[self.wrist_joint], self.tcp_position, self.recording.target))
        # 沿视线提到模型前方，标记的屏幕位置和测量坐标保持一致。
        left, right = scene.camera
        if left.orthographic:
            points -= .15 * left.forward
        else:
            eye = .5 * (left.pos + right.pos)
            points += .08 * (eye - points)
        wrist, tcp, target = points
        orientation = np.eye(3).ravel()
        for start, end, color in ((wrist, tcp, GREEN), (tcp, target, ORANGE)):
            if np.linalg.norm(end - start) > 1e-8:
                line = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(line, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), start, orientation,
                                    np.array(color, dtype=np.float32))
                mujoco.mjv_connector(line, mujoco.mjtGeom.mjGEOM_LINE, 2.0, start, end)
                scene.ngeom += 1
        for position, radius, color in ((wrist, .019, PURPLE), (tcp, .013, GREEN), (target, .011, ORANGE)):
            marker = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(marker, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, radius),
                                position, orientation, np.array(color, dtype=np.float32))
            scene.ngeom += 1


def use_local_display():
    if sys.platform != "linux" or os.environ.get("DISPLAY"):
        return
    env = os.environ.copy()
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    try:
        session = subprocess.run(["systemctl", "--user", "show-environment"], env=env,
                                 capture_output=True, text=True, check=True, timeout=2)
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError("读取 5090 桌面显示设置失败，请在图形桌面会话中打开回放。") from error
    settings = dict(line.split("=", 1) for line in session.stdout.splitlines()
                    if line.startswith(("DISPLAY=", "XAUTHORITY=")))
    if not settings.get("DISPLAY"):
        raise RuntimeError("5090 当前没有可用的桌面显示，请先登录 5090 的图形桌面。")
    for key, value in settings.items():
        if value and not os.environ.get(key):
            os.environ[key] = value


def play(scene):
    use_local_display()
    from mujoco import viewer

    playback = (True, monotonic(), 0.0)
    times = scene.recording.times
    duration = times[-1] + 0.02

    def current_frame():
        playing, started, offset = playback
        cursor = (offset + monotonic() - started) % duration if playing else offset
        return int(np.searchsorted(times, cursor, side="right") - 1)

    def key(code):
        nonlocal playback
        index = current_frame()
        if code == 32:
            playback = (not playback[0], monotonic(), times[index])
        elif code in (262, 263, 268):
            next_index = 0 if code == 268 else np.clip(index + (1 if code == 262 else -1), 0, len(times) - 1)
            playback = (False, monotonic(), times[next_index])
        elif code == ord("G"):
            scene.show_reference = not scene.show_reference

    print("紫点为右腕关节原点，绿点为实测姿态的 TCP，橙点为键帽中心。空格暂停，左右键逐帧，Home 回到起点，G 显隐蓝色参考。",
          flush=True)
    scene.set_frame(0)
    with viewer.launch_passive(scene.model, scene.actual, key_callback=key,
                               show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            window.cam.lookat[:] = scene.camera.lookat
            window.cam.azimuth = scene.camera.azimuth
            window.cam.elevation = scene.camera.elevation
            window.cam.distance = scene.camera.distance
            window.opt.geomgroup[:] = scene.options.geomgroup
            window.opt.sitegroup[:] = scene.options.sitegroup
        while window.is_running():
            with window.lock():
                index = current_frame()
                scene.set_frame(index)
                window.user_scn.ngeom = 0
                scene.add_overlay(window.user_scn, window.cam)
                delta = scene.tcp_error_mm
            x, y, z = delta
            window.set_texts((None, None,
                              "Reference frame\nWrist origin / TCP / Button\nTCP to button\nX / Y / Z (TCP - button)\nKey plane (Y/Z)",
                              f"{scene.recording.steps[index] + 1}\nPurple / Green / Orange\n"
                              f"{np.linalg.norm(delta):.1f} mm\n{x:+.1f} / {y:+.1f} / {z:+.1f} mm\n"
                              f"{np.hypot(y, z):.1f} mm"))
            window.sync()
            sleep(.012)


def render_video(scene, output):
    from PIL import Image, ImageDraw, ImageFont

    width, height, fps = 960, 600, 50
    scene.model.vis.global_.offwidth = width
    scene.model.vis.global_.offheight = height
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font = ImageFont.truetype(font_path, 19)
    title_font = ImageFont.truetype(font_path, 26)
    rec = scene.recording
    frame_count = round(rec.times[-1] * fps) + 1
    indices = np.searchsorted(rec.times, np.arange(frame_count) / fps, side="right") - 1
    indices[-1] = len(rec.times) - 1
    with mujoco.Renderer(scene.model, height, width) as renderer, subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(output)], stdin=subprocess.PIPE,
    ) as video:
        for index in indices:
            scene.set_frame(index)
            renderer.update_scene(scene.actual, camera=scene.camera, scene_option=scene.options)
            scene.add_overlay(renderer.scene)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, width, 104), fill="#131c2b")
            draw.text((20, 9), "G1 按键跟踪回放", font=title_font, fill="white")
            draw.text((20, 46), "实测姿态", font=font, fill="#e6e9ed")
            draw.text((121, 46), "修正参考" + ("（复算）" if rec.rebuilt else ""), font=font, fill="#70b9ff")
            draw.text((20, 74), "● 腕关节原点", font=font, fill="#da77ff")
            draw.text((169, 74), "● 实测 TCP", font=font, fill="#55ff86")
            draw.text((306, 74), "● 键帽中心", font=font, fill="#ffb05a")
            draw.text((505, 15), f"第 {rec.action} 次动作　{rec.times[index]:5.2f} 秒　最大关节角差 {scene.errors[index].max():.1f}°",
                      font=font, fill="white")
            delta = scene.tcp_error_mm
            x, y, z = delta
            draw.text((505, 46), f"参考第 {rec.steps[index] + 1:3d} 帧　TCP 到键心 {np.linalg.norm(delta):.1f} mm",
                      font=font, fill="#c6d4e8")
            draw.text((505, 74), f"X {x:+.1f}　Y {y:+.1f}　Z {z:+.1f} mm",
                      font=font, fill="#c6d4e8")
            video.stdin.write(image.tobytes())
        video.stdin.close()
        if video.wait():
            raise RuntimeError("视频编码失败")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run", type=Path, help="播放指定本地运行目录")
    source.add_argument("--robot", help=f"指定真机登录地址，默认 {DEFAULT_ROBOT}")
    parser.add_argument("--action", type=int, help="同一运行中的第几次按键，默认最后一次")
    parser.add_argument("--tcp-offset-mm", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="以右腕偏航关节原点为起点的局部 TCP 偏移，单位毫米，默认取橡胶手中指指尖")
    parser.add_argument("--video", type=Path, help="将回放保存为视频")
    args = parser.parse_args()
    try:
        if args.run is not None:
            rec = load_recording(args.run, args.action)
        else:
            rec = load_robot(args.robot or DEFAULT_ROBOT, args.action)
        print(f"{rec.name} 第 {rec.action} 次按键，{len(rec.times)} 个控制周期，"
              f"参考第 {rec.steps[0] + 1} 至 {rec.steps[-1] + 1} 帧"
              + ("，参考按原运行参数复算" if rec.rebuilt else ""), flush=True)
        scene = ReplayScene(rec, args.tcp_offset_mm)
        if args.video is None:
            play(scene)
        else:
            render_video(scene, args.video)
    except (KeyError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError, tarfile.TarError) as error:
        parser.exit(1, f"回放失败：{error}\n")


if __name__ == "__main__":
    main()
