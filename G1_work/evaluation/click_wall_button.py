"""鼠标在墙面放置弹簧按钮，按 Enter 运行视觉引导的 G1 按键任务。"""

from time import monotonic
import tkinter as tk
from tkinter import ttk

from evaluation import visual_wall_buttons as visual

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageTk
import torch


START = visual.SCENES[0][1]
WALL_X = visual.SCENES[0][2]
BUTTON = "selected_button"
OVERVIEW = "overview"
HEAD = "head_rgbd"
VIEWS = {OVERVIEW: (704, 440), HEAD: (visual.WIDTH, visual.HEIGHT)}
LEVELS = {"low": "低位", "middle": "中位", "high": "高位"}


def click_scene(spec):
    visual.wall.add_wall(spec, wall_x=WALL_X, pads={BUTTON: (0., .85, None)})
    visual.add_head_camera(spec)
    eye = np.array([-1.6, -2.7, 1.55])
    forward = np.array([-.30, 0., .78]) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    spec.worldbody.add_camera(name=OVERVIEW, pos=eye, fovy=43,
                              xyaxes=np.r_[right, np.cross(right, forward)])


def pick_on_wall(model, data, camera, width, height, u, v, geom_groups):
    """用画面对应的相机射线拾取可见墙面，返回按钮轴座的横向位置和高度。"""
    if not (0 <= u < width and 0 <= v < height):
        return None
    i = model.camera(camera).id
    focal = height / (2 * np.tan(np.deg2rad(model.cam_fovy[i] / 2)))
    local = np.array([(u - (width-1)/2) / focal, ((height-1)/2 - v) / focal, -1.])
    direction = data.cam_xmat[i].reshape(3, 3) @ local
    direction /= np.linalg.norm(direction)
    origin = data.cam_xpos[i]
    geom = np.array([-1], np.int32)
    normal = np.zeros(3)
    dist = mujoco.mj_ray(model, data, origin, direction, geom_groups, True, -1, geom, normal)
    if dist < 0 or direction[0] <= 0:
        return None
    hit = model.geom(int(geom[0])).name
    if hit == "wall":
        if normal[0] > -.99:
            return None
    elif hit not in (BUTTON, BUTTON + "_mount"):
        return None
    wall = model.geom("wall")
    front = wall.pos[0] - wall.size[0]
    _, y, z = origin + direction * ((front-origin[0]) / direction[0])
    margin = visual.wall.RADIUS
    if abs(y-wall.pos[1])+margin > wall.size[1] or abs(z-wall.pos[2])+margin > wall.size[2]:
        return None
    return float(y), float(z)


class ClickWindow:
    def __init__(self, root, controller, rep, refs, decimation, library, overview, sensor):
        self.root, self.c, self.rep, self.refs = root, controller, rep, refs
        self.decimation, self.library = decimation, library
        self.overview, self.camera = overview, visual.ButtonCamera(sensor, controller.model)
        self.task = self.pending = self.selection = None
        self.state = "ready"
        self.last_result = None
        self.slider = controller.model.joint(BUTTON).qposadr.item()
        root.title("G1 视觉按键 · 14 万轮 motion")
        root.resizable(False, False)
        body = ttk.Frame(root, padding=10)
        body.grid()
        self.panels = {}
        scale = min(1., (root.winfo_screenwidth()-48)/(sum(w for w, _ in VIEWS.values())+20),
                    (root.winfo_screenheight()-150)/VIEWS[OVERVIEW][1])
        self.display_sizes = {name: (max(1, int(w*scale)), max(1, int(h*scale))) for name, (w,h) in VIEWS.items()}
        for col, (name, title) in enumerate(((OVERVIEW, "仿真全景"), (HEAD, "机载相机 · 实时输入"))):
            ttk.Label(body, text=title).grid(row=0, column=col, sticky="w")
            panel = tk.Label(body, borderwidth=0, highlightthickness=0, padx=0, pady=0, cursor="crosshair")
            panel.grid(row=1, column=col, sticky="nw", padx=(0, 8 if col == 0 else 0), pady=4)
            panel.bind("<Button-1>", lambda e, camera=name: self.pick(camera, e.x, e.y))
            self.panels[name] = panel
        self.status = tk.StringVar(root)
        ttk.Label(body, textvariable=self.status).grid(row=2, column=0, columnspan=2, sticky="w")
        ttk.Label(body, text="左键选墙面　 Enter 开始　 R 重新选点　 Esc 退出").grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(5, 0))
        root.bind("<Return>", self.start)
        root.bind("<KP_Enter>", self.start)
        root.bind("<Key-r>", self.prepare)
        root.bind("<Key-R>", self.prepare)
        root.bind("<Escape>", self.close)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.prepare()

    def put_image(self, name, rgb, pixel=None):
        img = Image.fromarray(rgb)
        if pixel is not None:
            u, v = pixel
            ImageDraw.Draw(img).ellipse((u-9, v-9, u+9, v+9), outline="#6dff97", width=2)
        size = self.display_sizes[name]
        if size != img.size:
            img = img.resize(size, Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img, master=self.root)
        panel = self.panels[name]
        panel.configure(image=photo)
        panel.image = photo

    def draw_overview(self):
        self.overview.update_scene(self.data, OVERVIEW, scene_option=self.camera.view)
        self.put_image(OVERVIEW, self.overview.render())

    def update_fixture(self, point):
        model = self.c.model
        if point is not None:
            model.body(BUTTON).pos[1:] = point
            model.geom(BUTTON + "_mount").pos[1:] = point
        for name in (BUTTON, BUTTON + "_mount"):
            model.geom(name).rgba[3] = float(point is not None)
        self.selection = point
        mujoco.mj_forward(model, self.data)
        self.draw_overview()
        rgb, _ = self.camera.read(self.data)
        self.put_image(HEAD, rgb)

    def cancel(self):
        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.pending = None
        if self.task is not None:
            self.task.close()
            self.task = None

    def prepare(self, event=None):
        self.cancel()
        self.state, self.last_result = "ready", None
        self.data = visual.ready_pose(self.c, self.refs, START)
        self.update_fixture(None)
        self.status.set("准备就绪。在任一画面中点击墙面，放置红色按钮。")

    def pick(self, name, x, y):
        if self.state != "ready":
            return
        self.root.focus_set()
        width, height = VIEWS[name]
        sw, sh = self.display_sizes[name]
        point = pick_on_wall(self.c.model, self.data, name, width, height,
                             (x+.5)*width/sw-.5, (y+.5)*height/sh-.5, self.camera.view.geomgroup)
        self.update_fixture(point)
        if point is None:
            self.status.set("请点击墙的正面，并给圆形按钮留出边缘空间。")
        else:
            self.status.set(f"已放置按钮，高度 {point[1]:.2f} 米。按 Enter 开始，或再次点击调整位置。")

    def start(self, event=None):
        if self.state != "ready":
            return
        if self.selection is None:
            self.status.set("先点击墙面放置按钮，再按 Enter。")
            return
        self.state = "running"
        self.task = visual.episode_steps(self.c, self.rep, self.refs, self.decimation, self.library,
                                         self.camera, "click", START, BUTTON, buttons=(BUTTON,), align_first=True)
        self.due = monotonic()
        self.tick()

    def tick(self):
        self.pending = None
        try:
            self.data, rgb, pixel, stage, template = next(self.task)
        except StopIteration as done:
            self.state, self.task, self.last_result = "done", None, done.value
            row = self.last_result
            if row["success"]:
                verdict = "成功 · 已按下、回弹并站稳"
            elif row["reason"] != "动作结束":
                verdict = row["reason"]
            elif row["trigger_s"] is None:
                verdict = "动作结束 · 按键未触发"
            else:
                verdict = "已触发 · 回弹或站稳条件未满足"
            self.draw_overview()
            message = f"{verdict}　最大行程 {row['peak_mm']:.1f} 毫米　按 R 再试"
            self.status.set(message)
            print(message, flush=True)
            return
        step = round(self.data.time / visual.wall.DT)
        if step % 5 == 0:
            self.put_image(HEAD, rgb, pixel)
        if step % 2 == 0:
            self.draw_overview()
            travel = max(0., self.data.qpos[self.slider]*1000)
            self.status.set(f"{stage}　自动选择{LEVELS[template]}动作　按键行程 {travel:.1f} 毫米　"
                            f"仿真时间 {self.data.time:.1f} 秒")
        now = monotonic()
        self.due = max(self.due + visual.wall.DT, now)
        self.pending = self.root.after(max(1, round((self.due-now)*1000)), self.tick)

    def close(self, event=None):
        self.cancel()
        self.root.destroy()


def main():
    from deploy.play_official_comparison import RUN
    from evaluation.reference_walk import WalkingLibrary

    try:
        root = tk.Tk()
    except tk.TclError as err:
        raise SystemExit(f"请在图形桌面的终端运行。窗口初始化失败：{err}") from err
    root.withdraw()
    torch.set_num_threads(2)
    print("正在加载 14 万轮纯动作权重和行走动作库。", flush=True)
    c, rep, refs, decimation = visual.wall.setup(click_scene)
    library = WalkingLibrary(c, RUN / "data/motions.jsonl")
    ow, oh = VIEWS[OVERVIEW]
    with (mujoco.Renderer(c.model, oh, ow) as overview,
          mujoco.Renderer(c.model, visual.HEIGHT, visual.WIDTH) as sensor):
        ClickWindow(root, c, rep, refs, decimation, library, overview, sensor)
        root.deiconify()
        root.mainloop()


if __name__ == "__main__":
    visual.wall.use_official_sources()
    main()
