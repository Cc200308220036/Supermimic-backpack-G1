"""在高清原生 MuJoCo 窗口中，用键盘控制背包 G1 的速度和方向。"""

import argparse
import os
from pathlib import Path
import sys
from time import monotonic

import glfw
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from OpenGL import GL

from deploy.native_velocity import load_session
from deploy.run_motion import rotation


class VelocityOverlay:
    def __init__(self):
        font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
        self.font = ImageFont.truetype(font, 24)
        self.title_font = ImageFont.truetype(font, 30)

    def images(self, viewport, session, actual, realtime, following):
        width, height = viewport.width, viewport.height
        panel = Image.new("RGB", (620, 344), (18, 27, 40))
        draw = ImageDraw.Draw(panel)
        draw.text((20, 12), "背包 G1 · 速度交互", font=self.title_font, fill="#edf4fc")
        draw.text((20, 62), "水平朝向坐标" if session.heading_coordinates else "机身坐标",
                  font=self.font, fill="#9aaec5")
        draw.text((200, 62), "前进 m/s    侧移 m/s    转向 rad/s", font=self.font, fill="#9aaec5")
        for y, label, value, color in (
            (102, "目标", session.command.target, "#44acff"),
            (142, "平滑指令", session.command.current, "#edf4fc"),
            (182, "实际", actual, "#ffac48"),
        ):
            draw.text((20, y), label, font=self.font, fill=color)
            for x, number in zip((218, 352, 493), value, strict=True):
                draw.text((x, y), f"{number:+.2f}", font=self.font, fill=color)
        state = "姿态异常，按 R 复位" if session.failure else "已暂停" if session.paused else "运行中"
        draw.text((20, 224), f"{state}    {session.data.time:.1f} 秒    实时倍率 {realtime:.2f}×",
                  font=self.font, fill="#edf4fc")
        draw.text((20, 264), f"{'跟随视角' if following else '固定侧视'}    {width}×{height}    前后 -1～2 / 侧移 ±0.75 m/s",
                  font=self.font, fill="#9aaec5")
        draw.text((20, 304), f"权重 {session.label}    B 切换", font=self.font, fill="#edf4fc")
        help_image = Image.new("RGB", (1160, 96), (18, 27, 40))
        help_draw = ImageDraw.Draw(help_image)
        help_draw.text((18, 12), "W / S 调速    A / D 转向    Q / E 侧移    Z 直行    空格 减速到零", font=self.font, fill="#edf4fc")
        help_draw.text((18, 53), "B 切换权重    P 暂停    R 复位    C 视角    F11 全屏    Esc 退出    蓝色：目标    橙色：实际", font=self.font, fill="#9aaec5")
        scale = min(1., max(1, width - 32) / help_image.width, max(1, height - 32) / 460)
        images = []
        for picture, top in ((panel, True), (help_image, False)):
            if scale < 1:
                picture = picture.resize((max(1, round(picture.width * scale)), max(1, round(picture.height * scale))))
            rect = mujoco.MjrRect(viewport.left + 16,
                                 viewport.bottom + (height - picture.height - 16 if top else 16),
                                 picture.width, picture.height)
            images.append((rect, np.asarray(picture)))
        return images


def add_arrow(scene, start, vector, color):
    if np.linalg.norm(vector) < .015:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), color)
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, .018, start, start + vector)
    scene.ngeom += 1


def setup_camera(camera, data, side=False):
    heading = rotation(data.qpos[3:7])[:, 0]
    yaw = np.degrees(np.arctan2(heading[1], heading[0]))
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth = yaw + (90 if side else 145)
    camera.elevation = -12 if side else -18
    camera.distance = 3.6
    camera.lookat[:] = (*data.qpos[:2], .8)


class NativeWindow:
    """MuJoCo 原生 OpenGL 渲染与 GLFW 桌面窗口。"""

    def __init__(self, session):
        self.session = session
        self.following = True
        self.fullscreen = False
        self.clock_reset = False
        self.window = None
        self.context = None
        self.overlay = VelocityOverlay()
        self.next_overlay = 0.
        self.overlay_images = []
        self.cursor = (0., 0.)

    def __enter__(self):
        if not glfw.init():
            raise RuntimeError("图形会话初始化失败，请在桌面终端启动")
        try:
            glfw.window_hint(glfw.SAMPLES, 4)
            self.window = glfw.create_window(1920, 1080, "MuJoCo · 背包 G1 速度交互", None, None)
            if not self.window:
                raise RuntimeError("原生窗口创建失败")
            glfw.make_context_current(self.window)
            glfw.swap_interval(1)
            model = self.session.model
            model.vis.quality.shadowsize = 4096
            model.vis.quality.offsamples = 4
            model.vis.global_.offwidth = 1920
            model.vis.global_.offheight = 1080
            self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
            self.scene = mujoco.MjvScene(model, maxgeom=10000)
            self.options = mujoco.MjvOption()
            self.options.sitegroup[:] = 0
            self.options.geomgroup[3:] = 0
            self.camera = mujoco.MjvCamera()
            setup_camera(self.camera, self.session.data)
            self.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
            glfw.set_key_callback(self.window, self.on_key)
            glfw.set_window_focus_callback(self.window, self.on_focus)
            glfw.set_cursor_pos_callback(self.window, self.on_mouse)
            glfw.set_scroll_callback(self.window, self.on_scroll)
            self.cursor = glfw.get_cursor_pos(self.window)
            width, height = glfw.get_framebuffer_size(self.window)
            print(f"原生画面：{width}×{height}，4 倍抗锯齿；物理步 5 ms，控制 50 Hz。", flush=True)
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.context is not None:
            self.context.free()
            self.context = None
        if self.window is not None:
            glfw.destroy_window(self.window)
            self.window = None
        glfw.terminate()

    def __exit__(self, *args):
        self.close()

    def on_key(self, window, key, scancode, action, mods):
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if key in (glfw.KEY_B, glfw.KEY_P, glfw.KEY_R, glfw.KEY_C, glfw.KEY_F11) and action == glfw.REPEAT:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_F11:
            if self.fullscreen:
                x, y, width, height = self.windowed
                glfw.set_window_monitor(window, None, x, y, width, height, 0)
            else:
                self.windowed = (*glfw.get_window_pos(window), *glfw.get_window_size(window))
                monitor = glfw.get_primary_monitor()
                mode = glfw.get_video_mode(monitor)
                glfw.set_window_monitor(window, monitor, 0, 0, *mode.size, mode.refresh_rate)
            self.fullscreen = not self.fullscreen
        elif key == glfw.KEY_C:
            self.following = not self.following
            setup_camera(self.camera, self.session.data, side=not self.following)
        else:
            self.session.key(key)
            reset = key == glfw.KEY_R or (key == glfw.KEY_B and len(self.session.controllers) > 1)
            self.clock_reset |= reset or key == glfw.KEY_P
            if reset:
                setup_camera(self.camera, self.session.data, side=not self.following)
            if key == glfw.KEY_B and reset:
                print(f"当前权重 {self.session.label}，已回到初始站姿。", flush=True)
        self.next_overlay = 0.

    def on_focus(self, window, focused):
        if not focused:
            self.session.command.set_target([0, 0, 0])

    def on_mouse(self, window, x, y):
        dx, dy = x - self.cursor[0], y - self.cursor[1]
        self.cursor = (x, y)
        left = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
        right = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS
        middle = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS
        if not (left or right or middle):
            return
        shift = (glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
                 or glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS)
        if right:
            move = mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
            self.following = False
        elif left:
            move = mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
        else:
            move = mujoco.mjtMouse.mjMOUSE_ZOOM
        height = max(1, glfw.get_window_size(window)[1])
        mujoco.mjv_moveCamera(self.session.model, move, dx / height, dy / height, self.camera)

    def on_scroll(self, window, xoffset, yoffset):
        mujoco.mjv_moveCamera(self.session.model, mujoco.mjtMouse.mjMOUSE_ZOOM,
                             0, -.05 * yoffset, self.camera)

    def render(self, realtime):
        session = self.session
        width, height = glfw.get_framebuffer_size(self.window)
        if width <= 0 or height <= 0:
            return
        viewport = mujoco.MjrRect(0, 0, width, height)
        if self.following:
            self.camera.lookat[:] = (*session.data.qpos[:2], .8)
        mujoco.mjv_updateScene(session.model, session.data, self.options, None, self.camera,
                              mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        base = session.command_frame()
        for z, velocity, color in (
            (.06, base @ np.r_[session.command.target[:2], 0.], [.15, .6, 1., 1.]),
            (.10, np.r_[session.data.qvel[:2], 0.], [1., .5, .12, 1.]),
        ):
            velocity[2] = 0
            add_arrow(self.scene, np.r_[session.data.qpos[:2], z], velocity * .65, color)
        mujoco.mjr_render(viewport, self.scene, self.context)
        now = monotonic()
        if now >= self.next_overlay or (width, height) != getattr(self, "last_size", None):
            self.overlay_images = self.overlay.images(viewport, session, session.velocity(), realtime, self.following)
            self.next_overlay = now + .1
            self.last_size = (width, height)
        GL.glDisable(GL.GL_DEPTH_TEST)
        for rect, picture in self.overlay_images:
            mujoco.mjr_drawPixels(np.ascontiguousarray(picture[::-1]).ravel(), None, rect, self.context)
        GL.glEnable(GL.GL_DEPTH_TEST)


def play(session):
    print("W/S 调前后 -1～2 m/s；A/D 调转向 ±1 rad/s；Q/E 调侧移 ±0.75 m/s；Z 恢复直行；空格减速到零。", flush=True)
    print("每次按键调整 0.1。P 暂停；R 复位；C 切换跟随/固定侧视。", flush=True)
    print(f"当前权重 {session.label}；B 切换权重并复位。", flush=True)
    print("F11 全屏；Esc 退出；鼠标拖动旋转，滚轮缩放。窗口失去焦点时目标归零。", flush=True)
    with NativeWindow(session) as view:
        next_step = next_frame = measured_at = monotonic()
        sim_at = session.data.time
        realtime = 1.
        failure = ""
        while not glfw.window_should_close(view.window):
            glfw.poll_events()
            now = monotonic()
            if view.clock_reset:
                next_step = measured_at = now
                sim_at = session.data.time
                view.clock_reset = False
            if now >= next_step:
                session.step()
                next_step += session.dt
                if monotonic() - next_step > session.dt:
                    next_step = monotonic()
            if now - measured_at >= .5:
                realtime = (session.data.time - sim_at) / (now - measured_at)
                measured_at, sim_at = now, session.data.time
            if session.failure and session.failure != failure:
                print(f"{session.failure}，已暂停，R 回到初始站姿。", flush=True)
            failure = session.failure
            if now >= next_frame:
                view.render(realtime)
                glfw.swap_buffers(view.window)
                next_frame = now + 1 / 60
            glfw.wait_events_timeout(max(.001, min(next_step, next_frame) - monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="包含速度编码器的检查点目录或 actor.pt")
    parser.add_argument("--reference", type=Path, help="初始站姿文件，默认使用该训练目录的静止参考")
    parser.add_argument("--device", default="cuda:0", help="动作计算设备，默认 cuda:0")
    parser.add_argument("--compare-checkpoint", type=Path, action="append", default=[],
                        help="追加一份对比权重，可多次指定，按 B 依次切换")
    parser.add_argument("--named-compare-checkpoint", dest="compare_checkpoint", nargs=2,
                        action="append", metavar=("检查点目录", "简称"),
                        help="追加一份带简称的对比权重")
    parser.add_argument("--start-with-compare", action="store_true", help="启动时展示最后追加的权重")
    args = parser.parse_args()
    if args.start_with_compare and not args.compare_checkpoint:
        parser.error("--start-with-compare 需要同时指定对比权重")
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        parser.error("请从桌面终端启动原生窗口")
    torch.set_num_threads(2)
    comparisons = [(item, "") if isinstance(item, Path) else (Path(item[0]), item[1])
                   for item in args.compare_checkpoint]
    session = load_session(args.checkpoint, args.reference, args.device,
                           [path for path, _ in comparisons], start_with_compare=args.start_with_compare,
                           compare_labels=[label for _, label in comparisons])
    print(f"已载入 {args.checkpoint}，设备 {args.device}。", flush=True)
    for checkpoint, label in comparisons:
        suffix = f"（{label}）" if label else ""
        print(f"已载入切换权重 {checkpoint}{suffix}。", flush=True)
    play(session)


if __name__ == "__main__":
    main()
