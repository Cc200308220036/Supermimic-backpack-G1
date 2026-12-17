"""在 MuJoCo 桌面窗口用 1 接管、2 切换站姿、3 按墙面按钮。"""

import argparse
from collections import deque
from time import monotonic

import glfw
import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw, ImageFont

import motion_deploy as deploy
from motion_sequence import Phase
from evaluation.wall_buttons import RELEASE
from standing_sim import DEFAULT_Z, StandingSimulation
from wall_button import TARGET_XY, mujoco


def play(sim, window):
    keys = deque()
    actions = {glfw.KEY_1: "takeover", glfw.KEY_KP_1: "takeover",
               glfw.KEY_2: "stand", glfw.KEY_KP_2: "stand",
               glfw.KEY_3: "high", glfw.KEY_KP_3: "high"}

    def on_key(window, key, scancode, action, mods):
        if action == glfw.PRESS:
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)
            elif key in actions:
                keys.append(actions[key])

    glfw.set_key_callback(window, on_key)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (0.16, 0.0, 0.77)
    camera.azimuth, camera.elevation, camera.distance = 70, -10, 2.6
    cursor = glfw.get_cursor_pos(window)

    def rotate(window, x, y):
        nonlocal cursor
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
            height = max(1, glfw.get_window_size(window)[1])
            mujoco.mjv_moveCamera(sim.model, mujoco.mjtMouse.mjMOUSE_ROTATE_V,
                                  (x - cursor[0]) / height, (y - cursor[1]) / height, camera)
        cursor = x, y

    def zoom(window, dx, dy):
        camera.distance = float(np.clip(camera.distance * np.exp(-0.10 * dy), 0.6, 8.0))

    glfw.set_cursor_pos_callback(window, rotate)
    glfw.set_scroll_callback(window, zoom)
    context = mujoco.MjrContext(sim.model, mujoco.mjtFontScale.mjFONTSCALE_150)
    try:
        scene = mujoco.MjvScene(sim.model, maxgeom=3000)
        options = mujoco.MjvOption()
        options.sitegroup[:] = 0
        options.geomgroup[3:] = 0
        font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", 20)
        message = "等待按 1 接管"
        failed = False
        target_declined = False
        previous_message = None
        next_tick = next_panel = monotonic()
        print("窗口内点按 1 接管，稳定后点按 2 切换站姿。站稳后点按 3 按墙面按钮，动作结束后自动回站。右键拖动旋转视角，滚轮缩放。", flush=True)
        while not glfw.window_should_close(window):
            glfw.poll_events()
            now = monotonic()
            while now >= next_tick:
                action = keys.popleft() if keys else None
                mask = sim.buttons.enable | sim.buttons.actions.get(action, 0)
                if not failed:
                    try:
                        if sim.control(mask):
                            for _ in range(sim.substeps):
                                sim.physics_step()
                            phase = sim.sequence.phase
                            if action == "high":
                                target_declined = phase == Phase.STAND and sim.sequence.stand_ready
                            elif phase == Phase.TO_STAND:
                                target_declined = False
                            if phase == Phase.HOLD:
                                message = "接管已稳定，按 2 切换站姿" if sim.sequence.hold_ready else "进入通用站姿，等待稳定"
                            elif phase == Phase.STAND:
                                if target_declined:
                                    message = "目标未执行，原因见启动终端"
                                elif not sim.sequence.stand_ready:
                                    message = "站姿保持，等待稳定"
                                elif sim.button_pressed:
                                    message = "已回站并站稳，按 3 可再次按键"
                                elif sim.button_pressed is False:
                                    message = "本次未触发按钮，已回站并站稳"
                                else:
                                    message = "站姿已稳定，按 3 按墙面按钮"
                            elif phase == Phase.WALL:
                                if not sim.button_pressed:
                                    message = "伸手按墙面按钮"
                                elif sim.button_travel > RELEASE:
                                    message = "墙面按钮已压下"
                                else:
                                    message = "按钮已回弹，正在收手"
                            else:
                                message = phase.value
                        elif action in ("stand", "high"):
                            message = "请先按 1 接管"
                    except (RuntimeError, ValueError) as error:
                        failed = True
                        message = "保护已触发，仿真停止"
                        print(error, flush=True)
                next_tick += deploy.PERIOD
                # 窗口长时间挂起后从当前时刻继续，保留固定的物理步长。
                if now - next_tick > 0.1:
                    next_tick = now + deploy.PERIOD
            width, height = glfw.get_framebuffer_size(window)
            if width > 0 and height > 0:
                viewport = mujoco.MjrRect(0, 0, width, height)
                mujoco.mjv_updateScene(sim.model, sim.data, options, None, camera,
                                       mujoco.mjtCatBit.mjCAT_ALL, scene)
                mujoco.mjr_render(viewport, scene, context)
                if now >= next_panel or message != previous_message:
                    tilt = np.degrees(np.arccos(np.clip(deploy.motion.rotation(sim.data.qpos[3:7])[2, 2], -1, 1)))
                    panel = Image.new("RGB", (440, 160), "#18232e")
                    draw = ImageDraw.Draw(panel)
                    draw.text((13, 5), message, font=font, fill="#ffffff")
                    draw.text((13, 37), f"仿真 {sim.data.time:.1f} 秒    骨盆倾角 {tilt:.2f}°", font=font, fill="#c8d8e4")
                    draw.text((13, 67), f"键帽行程 {sim.button_travel*1000:.1f} 毫米    峰值 {sim.button_peak*1000:.1f} 毫米",
                              font=font, fill="#c8d8e4")
                    x, y, z = sim.target
                    draw.text((13, 97), f"输入目标（米）  {x:g}   {y:g}   {z:g}", font=font, fill="#c8d8e4")
                    draw.text((13, 127), "1 接管    2 站姿    3 按按钮    Esc 退出", font=font, fill="#d5e8ff")
                    pixels = np.ascontiguousarray(np.asarray(panel)[::-1]).ravel()
                    next_panel = now + 0.2
                GL.glDisable(GL.GL_DEPTH_TEST)
                mujoco.mjr_drawPixels(pixels, None, mujoco.MjrRect(12, height - 172, 440, 160), context)
                GL.glEnable(GL.GL_DEPTH_TEST)
                glfw.swap_buffers(window)
            if message != previous_message:
                print(f"{sim.data.time:7.2f} 秒  {message}", flush=True)
                previous_message = message
            delay = next_tick - monotonic()
            if delay > 0:
                glfw.wait_events_timeout(delay)
    finally:
        context.free()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=deploy.workspace_path, default=deploy.motion.MODEL_PATH,
                        help="十帧动作 ONNX 模型，默认使用 76000 轮")
    target_args = parser.add_mutually_exclusive_group()
    target_args.add_argument("--z", metavar="Z", type=float, default=DEFAULT_Z,
                             help="键帽中心相对仿真初始骨盆的高度，上为正，单位为米")
    target_args.add_argument("--target", nargs=3, metavar=("X", "Y", "Z"), type=float,
                             help="键帽中心相对仿真初始骨盆的坐标，前、左、上为正，单位为米")
    args = parser.parse_args()
    target = args.target if args.target is not None else (*TARGET_XY, args.z)
    if not np.isfinite(target).all():
        parser.error("目标坐标应为有限数值，单位为米")
    if not glfw.init():
        raise SystemExit("请在 5090 主机的桌面终端启动 MuJoCo 窗口。")
    try:
        sim = StandingSimulation(args.model)
        try:
            sim.reset(target[2], xy=target[:2])
        except ValueError as error:
            parser.error(str(error))
        x, y, z = sim.target
        title = f"MuJoCo · G1 墙面按键 · 骨盆目标 ({x:g}, {y:g}, {z:g}) 米"
        window = glfw.create_window(1280, 800, title, None, None)
        if not window:
            raise RuntimeError("MuJoCo 图形窗口创建失败")
        try:
            glfw.make_context_current(window)
            glfw.swap_interval(1)
            play(sim, window)
        finally:
            glfw.destroy_window(window)
    finally:
        glfw.terminate()


if __name__ == "__main__":
    main()
