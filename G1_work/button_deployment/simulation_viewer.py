"""在 MuJoCo 窗口内输入测量骨盆坐标并运行按键仿真。"""

from time import monotonic
from textwrap import wrap

import glfw
import mujoco
import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw, ImageFont


TITLE = "MuJoCo · G1 坐标按键"
PANEL_WIDTH = 340
FIELD = (24, 115, 316, 164)
RUN_BUTTON = (24, 179, 316, 224)
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


class SimulationWindow:
    def __init__(self, window, initial_target, preflight):
        self.window = window
        self.preflight = preflight
        self.entry = ("0.430 -0.060 0.5498" if initial_target is None
                      else " ".join(f"{value:g}" for value in initial_target))
        self.selected = True
        self.submitted = False
        self.running = False
        self.message = "输入键帽位置后做真机只读预检" if preflight else "输入键帽位置后执行仿真"
        self.phase = self.reference = ""
        self.time = self.travel = 0.0
        self.context = self.model = self.data = None
        self.next_draw = 0.0
        self.fonts = {}
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = (0.23, 0.0, 0.85)
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 68, -12, 3.05
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3:] = 0
        self.options.sitegroup[:] = 0
        self.cursor = glfw.get_cursor_pos(window)
        glfw.set_key_callback(window, self.on_key)
        glfw.set_char_callback(window, self.on_char)
        glfw.set_mouse_button_callback(window, self.on_click)
        glfw.set_cursor_pos_callback(window, self.on_mouse)
        glfw.set_scroll_callback(window, self.on_scroll)

    def close(self):
        if self.context is not None:
            self.context.free()

    def on_key(self, window, key, _scancode, action, mods):
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif not self.running:
            if key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER) and action == glfw.PRESS:
                self.submitted = True
            elif key == glfw.KEY_BACKSPACE:
                self.entry = "" if self.selected else self.entry[:-1]
                self.selected = False
            elif mods & (glfw.MOD_CONTROL | glfw.MOD_SUPER):
                if key == glfw.KEY_A:
                    self.selected = True
                elif key == glfw.KEY_V:
                    text = glfw.get_clipboard_string(window)
                    if text:
                        if isinstance(text, bytes):
                            text = text.decode("utf-8", errors="replace")
                        self.insert(" ".join(text.split()))

    def on_char(self, _window, codepoint):
        char = chr(codepoint)
        if not self.running and char in "0123456789eE+-. ,()[]，":
            self.insert(char)

    def insert(self, text):
        self.entry = ((self.entry if not self.selected else "") + text)[:80]
        self.selected = False

    def on_click(self, window, button, action, _mods):
        if button != glfw.MOUSE_BUTTON_LEFT or action != glfw.PRESS or self.running:
            return
        x, y = glfw.get_cursor_pos(window)
        x -= glfw.get_window_size(window)[0] - PANEL_WIDTH
        if RUN_BUTTON[0] <= x <= RUN_BUTTON[2] and RUN_BUTTON[1] <= y <= RUN_BUTTON[3]:
            self.submitted = True
        elif FIELD[0] <= x <= FIELD[2] and FIELD[1] <= y <= FIELD[3]:
            self.selected = True

    def on_mouse(self, window, x, y):
        dx, dy = x - self.cursor[0], y - self.cursor[1]
        self.cursor = x, y
        width, height = glfw.get_window_size(window)
        if x < width - PANEL_WIDTH and self.model is not None and height > 0:
            if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
                mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ROTATE_V,
                                      dx / height, dy / height, self.scene, self.camera)

    def on_scroll(self, window, _dx, dy):
        if self.cursor[0] < glfw.get_window_size(window)[0] - PANEL_WIDTH:
            self.camera.distance = float(np.clip(self.camera.distance * np.exp(-.1 * dy), .7, 7.))

    def set_scene(self, model, data):
        if self.model is not model:
            self.close()
            self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
            self.scene = mujoco.MjvScene(model, maxgeom=4000)
            self.model = model
            self.started = monotonic() - data.time
        self.data = data

    def frame(self, model, data, phase, travel, reference):
        self.set_scene(model, data)
        self.phase, self.reference = phase, reference
        self.time, self.travel = data.time, travel
        wait = self.started + data.time - monotonic()
        if wait > 0:
            glfw.wait_events_timeout(wait)
        else:
            glfw.poll_events()
        if glfw.window_should_close(self.window):
            raise InterruptedError("仿真窗口已关闭")
        if monotonic() >= self.next_draw:
            self.draw()
            self.next_draw = monotonic() + .025

    def wait_for_preflight(self):
        glfw.wait_events_timeout(.05)
        if glfw.window_should_close(self.window):
            raise InterruptedError("预检窗口已关闭")
        self.draw()

    def panel(self, width, height):
        scale = width / PANEL_WIDTH
        image = Image.new("RGB", (width, height), "#111b27")
        draw = ImageDraw.Draw(image)

        def rectangle(box, fill, outline=None):
            draw.rounded_rectangle(tuple(round(v * scale) for v in box), radius=round(8 * scale),
                                   fill=fill, outline=outline, width=max(1, round(scale)))

        def text(x, y, value, size, color="#edf4fa"):
            px = max(1, round(size * scale))
            if px not in self.fonts:
                self.fonts[px] = ImageFont.truetype(FONT, px)
            draw.text((round(x * scale), round(y * scale)), value, font=self.fonts[px], fill=color)

        text(24, 28, "键帽坐标", 25)
        text(24, 73, "X 前  ·  Y 左  ·  Z 上，单位米", 15, "#a6b8c9")
        rectangle(FIELD, "#193649" if self.selected and not self.running else "#202e3d", "#5aa6bf")
        displayed = self.entry if len(self.entry) <= 36 else self.entry[:35] + "…"
        text(35, 127, displayed or "X Y Z", 15 if len(displayed) > 24 else 19,
             "#edf4fa" if self.entry else "#a6b8c9")
        rectangle(RUN_BUTTON, "#294252" if self.running else "#217189")
        if self.preflight:
            label = "正在只读预检" if self.running else "只读预检  Enter"
        else:
            label = "仿真运行中" if self.running else "执行按键  Enter"
        text(40, 190, label, 18)
        text(24, 238, "Ctrl+A 全选   Ctrl+V 粘贴   Esc 关闭", 13, "#a6b8c9")
        text(24, 284, "执行状态", 19)
        for i, line in enumerate(wrap(self.phase or self.message, 16)[:3]):
            text(24, 322 + i * 26, line, 17)
        if self.reference:
            for i, line in enumerate(wrap(self.reference, 28)[:2]):
                text(24, 409 + i * 20, line, 14, "#a6b8c9")
        if self.time:
            text(24, 460, f"{self.time:.1f} 秒  ·  键帽行程 {1000 * self.travel:.1f} 毫米", 15, "#a6b8c9")
        return np.ascontiguousarray(np.asarray(image)[::-1])

    def draw(self):
        width, height = glfw.get_framebuffer_size(self.window)
        window_width = glfw.get_window_size(self.window)[0]
        if not width or not height or not window_width:
            return
        panel_width = max(4, round(PANEL_WIDTH * width / window_width / 4) * 4)
        scene_width = width - panel_width
        if scene_width <= 0:
            return
        mujoco.mjv_updateScene(self.model, self.data, self.options, None, self.camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        mujoco.mjr_render(mujoco.MjrRect(0, 0, scene_width, height), self.scene, self.context)
        GL.glDisable(GL.GL_DEPTH_TEST)
        mujoco.mjr_drawPixels(self.panel(panel_width, height).ravel(), None,
                              mujoco.MjrRect(scene_width, 0, panel_width, height), self.context)
        glfw.swap_buffers(self.window)


def run_window(model_path, joint_names, pose, pelvis_height, initial_target, output, run_trial, *, preflight=False):
    if not glfw.init():
        raise RuntimeError("MuJoCo 图形窗口需要在桌面会话中启动")
    window = None
    viewer = None
    try:
        _, _, desktop_width, desktop_height = glfw.get_monitor_workarea(glfw.get_primary_monitor())
        width = min(1240, desktop_width - 32)
        height = min(760, desktop_height - 56)
        title = "MuJoCo · G1 真机只读预检" if preflight else TITLE
        window = glfw.create_window(width, height, title, None, None)
        if window is None:
            raise RuntimeError("MuJoCo 窗口创建失败")
        glfw.set_window_size_limits(window, min(800, width), min(550, height), glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        viewer = SimulationWindow(window, initial_target, preflight)
        model = mujoco.MjModel.from_xml_path(str(model_path))
        data = mujoco.MjData(model)
        q, base = pose
        data.qpos[2] = pelvis_height
        mujoco.mju_mat2Quat(data.qpos[3:7], base.ravel())
        data.qpos[[model.joint(name).qposadr.item() for name in joint_names]] = q
        mujoco.mj_forward(model, data)
        viewer.set_scene(model, data)
        trial = 0
        while not glfw.window_should_close(window):
            viewer.draw()
            glfw.wait_events_timeout(.05)
            if not viewer.submitted:
                continue
            viewer.submitted = False
            try:
                target = tuple(map(float, viewer.entry.strip("[]() ").replace(",", " ").replace("，", " ").split()))
                if len(target) != 3 or not np.isfinite(target).all():
                    raise ValueError
            except ValueError:
                viewer.phase = ""
                viewer.message = "请输入三个数值，例如 0.430 -0.060 0.5498"
                viewer.selected = True
                continue
            trial += 1
            viewer.running = True
            viewer.phase, viewer.reference = "", ""
            viewer.message = "正在读取真机站姿并选择参考" if preflight else "正在选择参考动作并计算轨迹"
            viewer.time = viewer.travel = 0.0
            viewer.draw()
            try:
                destination = output / f"trial-{trial:03d}" if output else None
                if preflight:
                    result = run_trial(target, destination, viewer.wait_for_preflight)
                    viewer.reference = result["reference"]
                    viewer.message = (f"只读预检通过，{result['samples']} 拍，"
                                      f"整拍最大 {result['cycle_ms_p99_max'][1]:.2f} 毫秒")
                else:
                    result = run_trial(target, destination, viewer.frame)
                    outcome = "按键完成" if result["success"] else "本次按键未完成"
                    viewer.message = f"{outcome}，峰值行程 {result['peak_travel_mm']:.2f} 毫米"
                    if result["success"]:
                        viewer.message += f"，回弹并站稳 {result['standing_after_press_s']:.1f} 秒"
            except InterruptedError:
                return 0
            except (AssertionError, OSError, RuntimeError, ValueError) as error:
                task = "真机预检" if preflight else "仿真"
                viewer.message = f"本次{task}未完成，{error}"
            finally:
                viewer.running = False
                viewer.phase = ""
                viewer.selected = True
        return 0
    finally:
        if viewer is not None:
            viewer.close()
        if window is not None:
            glfw.destroy_window(window)
        glfw.terminate()
