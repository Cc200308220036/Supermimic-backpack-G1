"""原生 MuJoCo 窗口：选取墙面按钮，切换动作权重执行走停和按键。"""

import argparse
from contextlib import ExitStack
import os
from time import monotonic

os.environ.setdefault("MUJOCO_GL", "glfw")

import glfw
import mujoco
import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw, ImageFont
import torch

from evaluation import visual_wall_buttons as visual


START = visual.SCENES[0][1]
WALL_X = visual.SCENES[0][2]
BUTTON = "selected_button"
HEAD = "head_rgbd"
LEVELS = {"low": "低位", "middle": "中位", "high": "高位"}


def click_scene(spec):
    visual.wall.add_wall(spec, wall_x=WALL_X, pads={BUTTON: (0.0, 0.85, None)})
    visual.add_head_camera(spec)


def valid_distance(value):
    distance = float(value)
    if not np.isfinite(distance) or not 0.8 <= distance <= 4.0:
        raise ValueError("起始墙距范围为 0.8～4.0 米")
    return distance


def pick_on_wall(model, data, camera, width, height, u, v, geom_groups):
    """由机载相机像素拾取墙面。"""
    if not (0 <= u < width and 0 <= v < height):
        return None
    i = model.camera(camera).id
    focal = height / (2 * np.tan(np.deg2rad(model.cam_fovy[i] / 2)))
    local = np.array(
        [(u - (width - 1) / 2) / focal, ((height - 1) / 2 - v) / focal, -1.0]
    )
    direction = data.cam_xmat[i].reshape(3, 3) @ local
    direction /= np.linalg.norm(direction)
    origin = data.cam_xpos[i]
    geom = np.array([-1], np.int32)
    normal = np.zeros(3)
    dist = mujoco.mj_ray(
        model, data, origin, direction, geom_groups, True, -1, geom, normal
    )
    if dist < 0 or direction[0] <= 0:
        return None
    hit = model.geom(int(geom[0])).name
    if hit == "wall":
        if normal[0] > -0.99:
            return None
    elif hit not in (BUTTON, BUTTON + "_mount"):
        return None
    front = model.geom("wall").pos[0] - model.geom("wall").size[0]
    point = origin + direction * ((front - origin[0]) / direction[0])
    return wall_point(model, point)


def wall_point(model, point):
    wall = model.geom("wall")
    y, z = point[1:]
    margin = visual.wall.RADIUS
    if (
        abs(y - wall.pos[1]) + margin > wall.size[1]
        or abs(z - wall.pos[2]) + margin > wall.size[2]
    ):
        return None
    return float(y), float(z)


class ClickSession:
    def __init__(
        self, controller, rep, refs, decimation, library, camera, actors, distance
    ):
        self.c, self.rep, self.refs, self.decimation = controller, rep, refs, decimation
        self.library, self.camera, self.actors = library, camera, actors
        self.distance = valid_distance(distance)
        self.weight = 0
        self.task = self.selection = self.last_result = None
        self.paused = False
        self.pixel = None
        self.reset()

    @property
    def label(self):
        return self.actors[self.weight][0]

    @property
    def start_position(self):
        wall = self.c.model.geom("wall")
        return (float(wall.pos[0] - wall.size[0] - self.distance), START[1])

    def cancel(self):
        if self.task is not None:
            self.task.close()
            self.task = None

    def reset(self):
        self.cancel()
        self.c.session = self.actors[self.weight][1]
        self.data = visual.ready_pose(self.c, self.refs, self.start_position)
        self.state, self.last_result, self.paused = "ready", None, False
        self.stage, self.pixel = "准备", None
        self.select(self.selection)

    def select(self, point):
        if self.state != "ready":
            return
        model = self.c.model
        if point is not None:
            model.body(BUTTON).pos[1:] = point
            model.geom(BUTTON + "_mount").pos[1:] = point
        for name in (BUTTON, BUTTON + "_mount"):
            model.geom(name).rgba[3] = float(point is not None)
        self.selection = point
        mujoco.mj_forward(model, self.data)
        self.rgb, _ = self.camera.read(self.data)
        self.message = (
            "点击墙面放置按钮"
            if point is None
            else f"按钮高度 {point[1]:.2f} 米，按 Enter 开始"
        )

    def change_distance(self, delta):
        self.distance = float(np.clip(round(self.distance + delta, 2), 0.8, 4.0))
        self.reset()

    def switch_weight(self):
        self.weight = (self.weight + 1) % len(self.actors)
        self.reset()
        print(
            f"当前权重：{self.label}，motion 模式，起始墙距 {self.distance:.2f} 米",
            flush=True,
        )

    def start(self):
        if self.state != "ready" or self.selection is None:
            return
        self.state, self.paused = "running", False
        self.task = visual.episode_steps(
            self.c,
            self.rep,
            self.refs,
            self.decimation,
            self.library,
            self.camera,
            self.label,
            self.start_position,
            BUTTON,
            buttons=(BUTTON,),
            align_first=True,
        )

    def step(self):
        if self.state != "running" or self.paused:
            return
        try:
            self.data, self.rgb, self.pixel, self.stage, template = next(self.task)
            self.message = f"{self.stage} · {LEVELS[template]}动作"
        except StopIteration as done:
            self.state, self.task, self.last_result = "done", None, done.value
            row = self.last_result
            self.message = (
                "成功：已按下、回弹并站稳"
                if row["success"]
                else row["reason"]
                if row["reason"] != "动作结束"
                else "动作结束，按键未触发"
                if row["trigger_s"] is None
                else "已触发，回弹或站稳尚待完成"
            )
            print(self.label, self.message, row, flush=True)


class NativeWindow:
    def __init__(self, session):
        self.s = session
        self.window = self.context = None
        self.fullscreen = False
        self.cursor = (0.0, 0.0)
        self.press_position = None
        font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
        self.font = ImageFont.truetype(font, 22)
        self.title_font = ImageFont.truetype(font, 27)
        self.next_panel = 0.0
        self.buttons = {}

    def __enter__(self):
        if not glfw.init():
            raise RuntimeError("图形会话初始化失败，请在桌面终端启动")
        try:
            glfw.default_window_hints()
            glfw.window_hint(glfw.SAMPLES, 4)
            self.window = glfw.create_window(
                1920, 1080, "MuJoCo · G1 走近墙面按键", None, None
            )
            if self.window is None:
                raise RuntimeError("原生窗口创建失败")
            glfw.make_context_current(self.window)
            glfw.swap_interval(1)
            model = self.s.c.model
            model.vis.quality.shadowsize = 4096
            model.vis.quality.offsamples = 4
            self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
            self.scene = mujoco.MjvScene(model, maxgeom=10000)
            self.options = self.s.camera.view
            self.camera = mujoco.MjvCamera()
            self.frame_camera()
            self.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
            glfw.set_key_callback(self.window, self.on_key)
            glfw.set_cursor_pos_callback(self.window, self.on_mouse)
            glfw.set_mouse_button_callback(self.window, self.on_button)
            glfw.set_scroll_callback(self.window, self.on_scroll)
            self.cursor = glfw.get_cursor_pos(self.window)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        self.s.cancel()
        if self.context is not None:
            glfw.make_context_current(self.window)
            self.context.free()
        if self.window is not None:
            glfw.destroy_window(self.window)

    def frame_camera(self):
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.azimuth, self.camera.elevation = 35, -15
        self.camera.lookat[:] = [(self.s.start_position[0] + WALL_X) / 2, 0, 0.8]
        self.camera.distance = 2.8 + 0.65 * self.s.distance

    def on_key(self, window, key, scancode, action, mods):
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if action == glfw.REPEAT and key not in (
            glfw.KEY_LEFT_BRACKET,
            glfw.KEY_RIGHT_BRACKET,
        ):
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
            self.s.start()
        elif key == glfw.KEY_SPACE:
            self.s.paused = not self.s.paused
        elif key == glfw.KEY_B:
            self.s.switch_weight()
        elif key == glfw.KEY_R:
            self.s.reset()
        elif key in (glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET):
            self.s.change_distance(-0.1 if key == glfw.KEY_LEFT_BRACKET else 0.1)
            self.frame_camera()
        elif key == glfw.KEY_C:
            self.frame_camera()
        elif key == glfw.KEY_F11:
            if self.fullscreen:
                x, y, w, h = self.windowed
                glfw.set_window_monitor(window, None, x, y, w, h, 0)
            else:
                self.windowed = (
                    *glfw.get_window_pos(window),
                    *glfw.get_window_size(window),
                )
                monitor = glfw.get_primary_monitor()
                mode = glfw.get_video_mode(monitor)
                glfw.set_window_monitor(
                    window, monitor, 0, 0, *mode.size, mode.refresh_rate
                )
            self.fullscreen = not self.fullscreen
        self.next_panel = 0.0

    def on_mouse(self, window, x, y):
        dx, dy = x - self.cursor[0], y - self.cursor[1]
        self.cursor = (x, y)
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
            shift = glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
            move = (
                mujoco.mjtMouse.mjMOUSE_MOVE_V
                if shift
                else mujoco.mjtMouse.mjMOUSE_ROTATE_V
            )
            height = max(1, glfw.get_window_size(window)[1])
            mujoco.mjv_moveCamera(
                self.s.c.model, move, dx / height, dy / height, self.camera
            )

    def on_scroll(self, window, xoffset, yoffset):
        self.camera.distance = float(
            np.clip(self.camera.distance * np.exp(-0.08 * yoffset), 0.3, 20.0)
        )

    def on_button(self, window, button, action, mods):
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        if action == glfw.PRESS:
            self.press_position = glfw.get_cursor_pos(window)
            return
        position = glfw.get_cursor_pos(window)
        if (
            self.press_position is None
            or np.linalg.norm(np.subtract(position, self.press_position)) > 5
        ):
            return
        ww, wh = glfw.get_window_size(window)
        fw, fh = glfw.get_framebuffer_size(window)
        x, y = position[0] * fw / max(1, ww), position[1] * fh / max(1, wh)
        if x >= self.main_width:
            px, py = (x - self.main_width) / self.panel_scale, y / self.panel_scale
            for key, rect in self.buttons.items():
                if rect[0] <= px <= rect[2] and rect[1] <= py <= rect[3]:
                    self.on_key(window, key, 0, glfw.PRESS, 0)
                    return
            if 20 <= px < 404 and 335 <= py < 623 and self.s.state == "ready":
                point = pick_on_wall(
                    self.s.c.model,
                    self.s.data,
                    HEAD,
                    visual.WIDTH,
                    visual.HEIGHT,
                    px - 20,
                    py - 335,
                    self.options.geomgroup,
                )
                self.s.select(point)
        elif self.s.state == "ready":
            selected = np.zeros(3)
            geom, flex, skin = (np.array([-1], dtype=np.int32) for _ in range(3))
            mujoco.mjv_select(
                self.s.c.model,
                self.s.data,
                self.options,
                self.main_width / fh,
                x / self.main_width,
                1 - y / fh,
                self.scene,
                selected,
                geom,
                flex,
                skin,
            )
            if geom[0] >= 0 and self.s.c.model.geom(int(geom[0])).name in (
                "wall",
                BUTTON,
                BUTTON + "_mount",
            ):
                self.s.select(wall_point(self.s.c.model, selected))
        self.next_panel = 0.0

    def panel(self, height):
        panel = Image.new(
            "RGB", (424, max(900, round(height / self.panel_scale))), (20, 29, 41)
        )
        draw = ImageDraw.Draw(panel)

        def text(y, value, color="#e9f0f7", font=None):
            draw.text((20, y), value, font=font or self.font, fill=color)

        text(18, "G1 · 走近墙面按键", font=self.title_font)
        text(65, self.s.label, "#69bdff")
        text(100, "motion 动作控制", "#a5b6c8")
        text(148, f"起始墙距   {self.s.distance:.2f} 米")
        text(180, "骨盆至墙面 · [ / ] 调整", "#a5b6c8")
        text(227, "已暂停" if self.s.paused else self.s.message)
        slider = self.s.c.model.joint(BUTTON).qposadr.item()
        text(
            263,
            f"仿真 {self.s.data.time:.1f} 秒    行程 {max(0, self.s.data.qpos[slider] * 1000):.1f} 毫米",
        )
        text(300, "机载相机 · 实时输入", "#a5b6c8")
        camera = Image.fromarray(self.s.rgb)
        if self.s.pixel is not None:
            u, v = self.s.pixel
            ImageDraw.Draw(camera).ellipse(
                (u - 8, v - 8, u + 8, v + 8), outline="#6dff97", width=2
            )
        panel.paste(camera, (20, 335))
        self.buttons = {
            glfw.KEY_LEFT_BRACKET: (288, 140, 338, 178),
            glfw.KEY_RIGHT_BRACKET: (350, 140, 400, 178),
            glfw.KEY_ENTER: (20, 648, 202, 696),
            glfw.KEY_R: (222, 648, 404, 696),
            glfw.KEY_B: (20, 710, 404, 758),
        }
        labels = {
            glfw.KEY_LEFT_BRACKET: "−",
            glfw.KEY_RIGHT_BRACKET: "+",
            glfw.KEY_ENTER: "Enter 开始",
            glfw.KEY_R: "R 复位",
            glfw.KEY_B: "B 切换权重并复位",
        }
        for key, rect in self.buttons.items():
            draw.rounded_rectangle(rect, radius=6, fill="#2e455f")
            draw.text(
                ((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2),
                labels[key],
                font=self.font,
                fill="white",
                anchor="mm",
            )
        for y, line in zip(
            (786, 820, 854),
            (
                "左键选墙面 · 右键拖动视角",
                "滚轮缩放 · 空格暂停 · C 取景",
                "F11 全屏 · Esc 退出",
            ),
        ):
            text(y, line, "#a5b6c8")
        return panel

    def render(self):
        glfw.make_context_current(self.window)
        width, height = glfw.get_framebuffer_size(self.window)
        if min(width, height) <= 0:
            return
        self.panel_scale = min(1.0, height / 900, width / 1000)
        panel_width = round(424 * self.panel_scale)
        self.main_width = width - panel_width
        viewport = mujoco.MjrRect(0, 0, self.main_width, height)
        mujoco.mjv_updateScene(
            self.s.c.model,
            self.s.data,
            self.options,
            None,
            self.camera,
            mujoco.mjtCatBit.mjCAT_ALL,
            self.scene,
        )
        mujoco.mjr_render(viewport, self.scene, self.context)
        now = monotonic()
        if now >= self.next_panel or getattr(self, "last_size", None) != (
            width,
            height,
        ):
            pic = self.panel(height).resize(
                (panel_width, height), Image.Resampling.LANCZOS
            )
            self.panel_pixels = np.ascontiguousarray(np.asarray(pic)[::-1]).ravel()
            self.next_panel = now + 0.1
            self.last_size = (width, height)
        GL.glDisable(GL.GL_DEPTH_TEST)
        mujoco.mjr_drawPixels(
            self.panel_pixels,
            None,
            mujoco.MjrRect(self.main_width, 0, panel_width, height),
            self.context,
        )
        GL.glEnable(GL.GL_DEPTH_TEST)


def load_click_actors(controller, representation):
    from deploy.play_official_comparison import RUN

    motion = (
        RUN / "official-motion-only-proprio10-150000/logs/SuperMimic-GenCoord-G1-Backpack"
        / "2026-12-03_23-52-39-2544276/checkpoints/iter-075999"
    )
    navigation = (
        RUN / "official-velocity-from-080000-proprio10/navigation-mixed-50000/logs"
        / "SuperMimic-GenCoord-G1/2026-12-03_00-44-21/checkpoints/step-050000"
    )
    return [
        (
            "纯动作 7.6 万轮 · 十帧观测",
            visual.wall.load_motion_actor(motion, controller, representation),
        ),
        ("纯动作 14 万轮", controller.session),
        (
            "导航接续 5 万轮 · 累计 20.5 万",
            visual.wall.load_motion_actor(navigation, controller, representation),
        ),
    ]


def main():
    from deploy.play_official_comparison import RUN
    from evaluation.reference_walk import WalkingLibrary

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--distance",
        type=valid_distance,
        default=WALL_X - START[0],
        help="起始骨盆至墙面距离，0.8～4.0 米",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    c, rep, refs, decimation = visual.wall.setup(click_scene)
    actors = load_click_actors(c, rep)
    library = WalkingLibrary(c, RUN / "data/motions.jsonl")
    with ExitStack() as cleanup:
        cleanup.callback(glfw.terminate)
        sensor = cleanup.enter_context(
            mujoco.Renderer(c.model, visual.HEIGHT, visual.WIDTH)
        )
        session = ClickSession(
            c,
            rep,
            refs,
            decimation,
            library,
            visual.ButtonCamera(sensor, c.model),
            actors,
            args.distance,
        )
        with NativeWindow(session) as window:
            print(
                "1920×1080 原生 MuJoCo 窗口。B 切换权重，[ / ] 调墙距，Enter 开始。",
                flush=True,
            )
            due = monotonic()
            while not glfw.window_should_close(window.window):
                glfw.poll_events()
                now = monotonic()
                if session.state == "running" and not session.paused and now >= due:
                    session.step()
                    due = max(due + visual.wall.DT, monotonic())
                elif session.state != "running" or session.paused:
                    due = now
                window.render()
                glfw.swap_buffers(window.window)


if __name__ == "__main__":
    visual.wall.use_official_sources()
    main()
