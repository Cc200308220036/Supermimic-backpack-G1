"""为 arm-swing-lift-1000-3000 录制高清三视角关键动作演示视频、优化前后同步对比视频与姿态对比抽帧图。"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import uniform_filter1d

ROOT = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206")
RUN = ROOT / "arm-swing-lift-1000-3000"
EVAL_DIR = RUN / "evaluation"
CKPT_DIR = RUN / "logs/SuperMimic-GenCoord-G1/2026-12-10_09-57-32/checkpoints"
PARENT_CKPT = ROOT / "leg-alignment-25000-5000/logs/SuperMimic-GenCoord-G1/2026-12-08_21-10-42/checkpoints/step-001000"
PARENT_EVAL = ROOT / "leg-alignment-25000-5000/evaluation/step-001000"

sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/palm-comparison")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/slow-walk-finetune")

from evaluate import DT, FPS  # noqa: E402
from prepare_slow_walk import Geometry, cfg, gait, heading  # noqa: E402
from record import font  # noqa: E402

BG = "#132026"
PANEL_BG = "#1b2d35"
WHITE = "#eef5f2"
MUTED = "#a8bcc2"
ACCENT = "#7de3c3"
AMBER = "#ffbe76"
CORAL = "#ff7675"
CYAN = "#74b9ff"


class MultiView:
    def __init__(self, model, width=480, height=450):
        self.model = model
        self.data = mujoco.MjData(model)
        self.width = width
        self.height = height
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.option = mujoco.MjvOption()
        self.option.sitegroup[:] = 0
        self.option.geomgroup[3:] = 0
        self.cam = mujoco.MjvCamera()

    def render(self, q, rel_azimuth, *, distance=2.20, elevation=-5.0, z_look=0.80):
        self.data.qpos[:] = q
        mujoco.mj_forward(self.model, self.data)
        self.cam.lookat[:] = [q[0], q[1], z_look]
        self.cam.azimuth = np.degrees(heading(q[3:7])) + rel_azimuth
        self.cam.elevation = elevation
        self.cam.distance = distance
        self.renderer.update_scene(self.data, camera=self.cam, scene_option=self.option)
        return Image.fromarray(self.renderer.render())

    def close(self):
        self.renderer.close()


def ckpt_path_of(label):
    if label == "parent-1k":
        return PARENT_CKPT
    return CKPT_DIR / label


def slow_npz_of(label):
    if label == "parent-1k":
        return PARENT_EVAL / "slow-0.npz"
    return EVAL_DIR / label / "slow-0.npz"


def run_schedule(model, c, feet, session, goals, pushes=None):
    """运行任意多段速度指令序列，可选在指定帧施加水平速度推力冲击。"""
    push_map = dict(pushes or [])
    ground_id = model.geom("terrain").id
    with np.load(cfg["inputs"]["standing_pose"]) as stance:
        d = gait.load_start(model, c, stance, 0, False)
    mujoco.mj_forward(model, d)
    history = np.tile(c.sensor(d, gait.rotation(d.qpos[3:7]), np.zeros(model.nu)), (10, 1))
    poses, twists, supports, tilts = [d.qpos.copy()], [], [], []
    torso = model.body("robot/torso_link").id
    fell = False
    for tick, goal in enumerate(goals):
        if tick in push_map:
            dv = push_map[tick]
            d.qvel[0] += dv[0]
            d.qvel[1] += dv[1]
        features = [x.ravel() for x in np.split(history, [3, 6, 35, 64], axis=1)]
        obs = np.concatenate([*features, goal]).astype(np.float32)[None]
        action = session.run(["actions"], {"obs": obs})[0][0]
        d.ctrl[c.ctrl] = c.offset + c.scale * action
        mujoco.mj_step(model, d, nstep=4)
        mujoco.mj_forward(model, d)
        rot = gait.rotation(d.qpos[3:7])
        history[:-1] = history[1:]
        history[-1] = c.sensor(d, rot, action)
        hd = rot[:2, 0] / np.linalg.norm(rot[:2, 0])
        vx, vy = d.qvel[:2]
        twists.append([hd @ [vx, vy], hd @ [vy, -vx], (rot @ d.qvel[3:6])[2]])
        force, _ = gait.contacts(model, d, c, feet, ground_id)
        supports.append(force)
        tilt = np.degrees(np.arccos(np.clip(d.xmat[torso, 8], -1, 1)))
        tilts.append(tilt)
        poses.append(d.qpos.copy())
        if not np.isfinite(d.qpos).all() or d.qpos[2] < 0.48 or tilt > 45.0:
            fell = True
            break
    return dict(
        qpos=np.array(poses),
        velocity=np.array(twists),
        force=np.array(supports),
        tilt=np.array(tilts),
        fell=fell,
    )


def build_segments(segs):
    """segs: list of (duration_s, end_cmd_3, label). Ramps smoothly from previous cmd."""
    cmds, labels = [], []
    prev = np.zeros(3, dtype=np.float32)
    for dur, end_cmd, label in segs:
        end = np.asarray(end_cmd, dtype=np.float32)
        n = round(dur * FPS)
        t = np.linspace(0.0, 1.0, n + 1)[1:, None]
        cmds.append(prev[None, :] + (end - prev)[None, :] * t)
        labels.extend([label] * n)
        prev = end
    return np.vstack(cmds).astype(np.float32), np.array(labels)


def compute_frame_telemetry(geo, names, mapping, qpos_seq):
    """为每一帧预计算左右足底离地高度(mm)、左右肩偏航(deg)、左右肘角(deg)、左右髋偏航(deg)。"""
    poses = qpos_seq[:, mapping]
    m_geo, d_geo = geo.model, geo.data

    def jidx(nm):
        return 7 + names.index(nm)

    l_shy, r_shy = jidx("left_shoulder_yaw_joint"), jidx("right_shoulder_yaw_joint")
    l_elb, r_elb = jidx("left_elbow_joint"), jidx("right_elbow_joint")
    l_hy, r_hy = jidx("left_hip_yaw_joint"), jidx("right_hip_yaw_joint")

    n = len(poses)
    sole_mm = np.zeros((n, 2), dtype=np.float32)
    for i in range(n):
        geo.place(poses[i])
        for s_i, group in enumerate(geo.soles):
            z = min(
                d_geo.geom_xpos[g, 2] - m_geo.geom_size[g, 0] - m_geo.geom_size[g, 1] * abs(d_geo.geom_xmat[g, 8])
                for g in group
            )
            sole_mm[i, s_i] = max(0.0, z * 1000.0)
    return dict(
        sole_mm=sole_mm,
        sh_yaw_deg=np.degrees(poses[:, [l_shy, r_shy]]),
        elb_deg=np.degrees(poses[:, [l_elb, r_elb]]),
        hip_yaw_deg=np.degrees(poses[:, [l_hy, r_hy]]),
    )


def open_ffmpeg(path, w, h, fps=25):
    tmp = path.with_suffix(".partial.mp4")
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-threads", "4", "-preset", "fast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE), tmp


def render_three_view_video(
    view, geo, names, mapping, out_path, title, subtitle, qpos, velocity, commands, labels, *, push_banners=None
):
    """渲染 1440x574 三视角（正面 + 左前45° + 侧面）高清视频，25 fps，含实时步态遥测栏。"""
    W, H = 1440, 574
    top_h = 56
    bot_h = 68
    img_h = H - top_h - bot_h  # 450
    col_w = W // 3  # 480

    f_title = font(22, True)
    f_sub = font(16, False)
    f_tag = font(15, True)
    f_hud = font(16, True)
    f_small = font(14, False)

    tel = compute_frame_telemetry(geo, names, mapping, qpos)
    n_ticks = len(velocity)
    v_smooth = np.column_stack([
        uniform_filter1d(velocity[:, i], FPS // 2, mode="nearest") if n_ticks >= 2 else velocity[:, i]
        for i in range(3)
    ])
    push_banners = push_banners or []

    proc, tmp = open_ffmpeg(out_path, W, H, fps=25)
    try:
        for i in range(0, n_ticks, 2):
            canvas = Image.new("RGB", (W, H), BG)
            draw = ImageDraw.Draw(canvas)
            q = qpos[min(i + 1, len(qpos) - 1)]

            # Top header
            draw.text((18, 12), title, fill=WHITE, font=f_title)
            draw.text((18, 37), subtitle, fill=MUTED, font=f_small)

            # Right-aligned phase & clock
            phase_txt = str(labels[min(i, len(labels) - 1)])
            draw.text((W - 18, 12), f"{phase_txt}   t = {i * DT:05.2f} s", fill=ACCENT, font=f_title, anchor="rt")
            cmd = commands[min(i, len(commands) - 1)]
            vs = v_smooth[min(i, n_ticks - 1)]
            draw.text(
                (W - 18, 38),
                f"指令 vx={cmd[0]:+.2f} vy={cmd[1]:+.2f} wz={cmd[2]:+.2f}  |  实测 vx={vs[0]:+.2f} vy={vs[1]:+.2f} wz={vs[2]:+.2f}",
                fill=WHITE, font=f_small, anchor="rt",
            )

            # 3 camera panels: Front (180), 3/4 (135), Side (90)
            views_spec = [
                ("正面视角 (Front)", 180, 2.25, -4.0),
                ("斜前 45° 视角 (3/4)", 135, 2.30, -7.0),
                ("侧面视角 (Side)", 90, 2.20, -4.0),
            ]
            for col_i, (vname, az, dist, elev) in enumerate(views_spec):
                im = view.render(q, az, distance=dist, elevation=elev, z_look=0.80)
                if im.size != (col_w, img_h):
                    im = ImageOps.fit(im, (col_w, img_h), Image.Resampling.LANCZOS)
                x0 = col_i * col_w
                canvas.paste(im, (x0, top_h))
                # Divider lines
                if col_i > 0:
                    draw.line((x0, top_h, x0, top_h + img_h), fill="#2c444e", width=2)
                # Label pill
                draw.rectangle((x0 + 8, top_h + 8, x0 + 188, top_h + 32), fill="#132026")
                draw.text((x0 + 16, top_h + 11), vname, fill=WHITE, font=f_tag)

            # Push banner overlay if within active push window
            for p_start, p_end, p_label in push_banners:
                if p_start <= i <= p_end:
                    bx0, by0, bx1, by1 = W // 2 - 220, top_h + 14, W // 2 + 220, top_h + 52
                    draw.rectangle((bx0, by0, bx1, by1), fill="#c0392b", outline="#ffbe76", width=2)
                    draw.text((W // 2, top_h + 33), p_label, fill=WHITE, font=f_title, anchor="mm")

            # Bottom telemetry HUD
            draw.rectangle((0, top_h + img_h, W, H), fill=PANEL_BG)
            draw.line((0, top_h + img_h, W, top_h + img_h), fill="#2e4a56", width=2)
            idx_t = min(i + 1, len(tel["sole_mm"]) - 1)
            sl, sr = tel["sole_mm"][idx_t]
            syl, syr = tel["sh_yaw_deg"][idx_t]
            el, er = tel["elb_deg"][idx_t]
            hyl, hyr = tel["hip_yaw_deg"][idx_t]

            y1 = top_h + img_h + 10
            y2 = top_h + img_h + 38
            draw.text((18, y1), f"足底离地高度  左 {sl:4.1f} mm / 右 {sr:4.1f} mm", fill=ACCENT, font=f_hud)
            draw.text((430, y1), f"肩偏航(防拧肩)  左 {syl:+5.1f}° / 右 {syr:+5.1f}°", fill=CYAN, font=f_hud)
            draw.text((845, y1), f"肘角  左 {el:4.1f}° / 右 {er:4.1f}°", fill=AMBER, font=f_hud)
            draw.text((1130, y1), f"髋偏航  左 {hyl:+4.1f}° / 右 {hyr:+4.1f}°", fill=WHITE, font=f_hud)

            # Progress bar
            px0, px1 = 18, W - 18
            py = y2 + 12
            draw.rectangle((px0, py - 4, px1, py + 4), fill="#2b424c")
            frac = i / max(1, n_ticks - 1)
            draw.rectangle((px0, py - 4, int(px0 + (px1 - px0) * frac), py + 4), fill=ACCENT)

            proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed for {out_path}")
    tmp.replace(out_path)
    print(f"[VIDEO] Saved {out_path.name} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)


def render_comparison_video(view, geo, names, mapping, labels_list, out_path):
    """3 列同步对比视频 (parent-1k vs 新前两名) 在 slow-0 逐档慢走与停稳，上排正面、下排侧面。"""
    assert len(labels_list) == 3
    col_w = 340
    row_h = 310
    top_h = 62
    mid_h = 26
    bot_h = 54
    W = col_w * 3  # 1020
    H = top_h + row_h + mid_h + row_h + bot_h  # 762

    f_title = font(21, True)
    f_col = font(17, True)
    f_small = font(14, False)
    f_hud = font(15, True)

    traces = []
    tels = []
    for lb in labels_list:
        with np.load(slow_npz_of(lb)) as z:
            tr = {k: z[k].copy() for k in z.files}
        traces.append(tr)
        tels.append(compute_frame_telemetry(geo, names, mapping, tr["qpos"]))

    goal = traces[0]["commands"][:, 0]
    phase = traces[0]["phase"]
    n_ticks = min(len(tr["velocity"]) for tr in traces)
    v_smooths = [
        uniform_filter1d(tr["velocity"][:n_ticks, 0], FPS // 2, mode="nearest")
        for tr in traces
    ]

    display_names = [
        ("优化前基线 (parent-1k)", AMBER),
        (f"补训备选 ({labels_list[1]})", CYAN),
        (f"补训最佳 ({labels_list[2]})", ACCENT),
    ]

    proc, tmp = open_ffmpeg(out_path, W, H, fps=25)
    try:
        for i in range(0, n_ticks, 2):
            canvas = Image.new("RGB", (W, H), BG)
            draw = ImageDraw.Draw(canvas)
            draw.text((16, 8), "摆臂自然度 + 极低速抬脚 优化前后同步对比（0.50→0.10 m/s 逐档慢走与停稳）", fill=WHITE, font=f_title)
            draw.text(
                (16, 36),
                f"当前阶段：{phase[i]}   指令前速：{goal[i]:.2f} m/s   时间：{i * DT:05.2f} s",
                fill=ACCENT, font=f_small,
            )

            for ci, ((dname, col_clr), tr, tel, vs) in enumerate(zip(display_names, traces, tels, v_smooths)):
                x0 = ci * col_w
                q = tr["qpos"][min(i + 1, len(tr["qpos"]) - 1)]
                # Front (top)
                im_f = ImageOps.fit(view.render(q, 180, distance=2.18, elevation=-4.0, z_look=0.80), (col_w - 4, row_h), Image.Resampling.LANCZOS)
                canvas.paste(im_f, (x0 + 2, top_h))
                # Middle caption bar
                draw.rectangle((x0 + 2, top_h + row_h, x0 + col_w - 2, top_h + row_h + mid_h), fill=PANEL_BG)
                draw.text((x0 + 10, top_h + row_h + 3), f"{dname}  实速 {vs[i]:.2f}", fill=col_clr, font=f_col)
                # Side (bottom)
                im_s = ImageOps.fit(view.render(q, 90, distance=2.15, elevation=-4.0, z_look=0.80), (col_w - 4, row_h), Image.Resampling.LANCZOS)
                canvas.paste(im_s, (x0 + 2, top_h + row_h + mid_h))

                # Corner tags
                draw.rectangle((x0 + 8, top_h + 6, x0 + 54, top_h + 26), fill="#132026")
                draw.text((x0 + 14, top_h + 8), "正面", fill=WHITE, font=f_small)
                draw.rectangle((x0 + 8, top_h + row_h + mid_h + 6, x0 + 54, top_h + row_h + mid_h + 26), fill="#132026")
                draw.text((x0 + 14, top_h + row_h + mid_h + 8), "侧面", fill=WHITE, font=f_small)

                # Bottom per-column live telemetry
                by = top_h + row_h * 2 + mid_h + 6
                idx_t = min(i + 1, len(tel["sole_mm"]) - 1)
                sw_max = float(max(tel["sole_mm"][idx_t]))
                shy_max = float(max(abs(tel["sh_yaw_deg"][idx_t])))
                elb_m = float(np.mean(tel["elb_deg"][idx_t]))
                draw.text((x0 + 10, by), f"足离地 {sw_max:4.1f} mm | |肩偏| {shy_max:4.1f}°", fill=col_clr, font=f_hud)
                draw.text((x0 + 10, by + 23), f"肘弯 {elb_m:4.1f}°  (左{tel['elb_deg'][idx_t,0]:.0f}°/右{tel['elb_deg'][idx_t,1]:.0f}°)", fill=MUTED, font=f_small)

            proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed for {out_path}")
    tmp.replace(out_path)
    print(f"[VIDEO] Saved {out_path.name} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)


def render_contact_sheet(model, c, feet, view, geo, names, mapping, row_labels, out_path):
    """生成 4 行 × 4 速档（0.50 / 0.30 / 0.10 / 1.25 m/s）正+侧峰值摆动抬脚抽帧图，供人工与视觉审查。"""
    f_title = font(24, True)
    f_row = font(18, True)
    f_col = font(17, True)
    f_small = font(14, False)

    # For each row, grab peak-swing frames at 0.50, 0.30, 0.10 (from slow-0.npz) and 1.25 m/s (quick rollout)
    gears = [
        ("0.50 m/s 摆动峰值", "保持 0.50", None),
        ("0.30 m/s 摆动峰值", "保持 0.30", None),
        ("0.10 m/s 极低速峰值", "保持 0.10", None),
        ("1.25 m/s 高速摆臂", None, 1.25),
    ]

    cell_w = 220  # each sub-view (Front or Side); pair = 440
    cell_h = 285
    row_lbl_w = 185
    top_h = 74
    col_hdr_h = 34
    pad = 8
    pair_w = cell_w * 2 + 2
    W = row_lbl_w + len(gears) * (pair_w + pad) + pad
    H = top_h + col_hdr_h + len(row_labels) * (cell_h + pad) + pad

    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((18, 12), "arm-swing-lift-1000-3000 优化前后关键速档姿态抽帧对比（均取摆动腿离地峰值帧）", fill=WHITE, font=f_title)
    draw.text((18, 44), "每格左=正面视角（看步宽/腿型/肩偏航/对称性），右=侧面视角（看摆动抬脚高度/屈膝/前后摆臂幅度与肘弯）", fill=MUTED, font=f_small)

    for ci, (gtitle, _, _) in enumerate(gears):
        cx = row_lbl_w + ci * (pair_w + pad)
        draw.rectangle((cx, top_h, cx + pair_w, top_h + col_hdr_h - 4), fill=PANEL_BG)
        draw.text((cx + pair_w // 2, top_h + 15), gtitle, fill=ACCENT, font=f_col, anchor="mm")

    for ri, lb in enumerate(row_labels):
        ry = top_h + col_hdr_h + ri * (cell_h + pad)
        with np.load(slow_npz_of(lb)) as z:
            slow_q = z["qpos"].copy()
            slow_ph = z["phase"].copy()
            slow_f = z["force"].copy()
        tel_slow = compute_frame_telemetry(geo, names, mapping, slow_q)

        # Quick 1.25 m/s rollout (6.5 s)
        sess = ReferenceEvaluator(onnx.load(str(ckpt_path_of(lb) / "policy_velocity.onnx")))
        g125, l125 = build_segments([(0.8, [0, 0, 0], "stand"), (1.5, [1.25, 0, 0], "ramp"), (4.0, [1.25, 0, 0], "cruise")])
        res125 = run_schedule(model, c, feet, sess, g125)
        tel_125 = compute_frame_telemetry(geo, names, mapping, res125["qpos"])

        # Row header card
        draw.rectangle((pad, ry, row_lbl_w - pad, ry + cell_h), fill=PANEL_BG)
        clr = AMBER if lb == "parent-1k" else (ACCENT if ri == len(row_labels) - 1 else WHITE)
        title_lb = "优化前基线\nparent-1k" if lb == "parent-1k" else f"新补训权重\n{lb}"
        draw.text((row_lbl_w // 2, ry + cell_h // 2), title_lb, fill=clr, font=f_row, anchor="mm", align="center")

        for ci, (_, ph_name, fast_spd) in enumerate(gears):
            cx = row_lbl_w + ci * (pair_w + pad)
            if ph_name is not None:
                idxs = np.flatnonzero(slow_ph == ph_name)
                # Drop first 0.6s settle
                idxs = idxs[int(0.6 * FPS) :]
                # Pick frame with highest single-foot sole clearance (at p95 level so not outlier)
                sw_h = np.maximum(tel_slow["sole_mm"][idxs + 1, 0], tel_slow["sole_mm"][idxs + 1, 1])
                target_h = np.percentile(sw_h, 92)
                best_k = int(idxs[np.argmin(np.abs(sw_h - target_h))])
                q = slow_q[best_k + 1]
                sl, sr = tel_slow["sole_mm"][best_k + 1]
                syl, syr = tel_slow["sh_yaw_deg"][best_k + 1]
                el, er = tel_slow["elb_deg"][best_k + 1]
            else:
                idxs = np.flatnonzero(l125 == "cruise")
                idxs = idxs[int(0.8 * FPS) :]
                sw_h = np.maximum(tel_125["sole_mm"][idxs + 1, 0], tel_125["sole_mm"][idxs + 1, 1])
                target_h = np.percentile(sw_h, 90)
                best_k = int(idxs[np.argmin(np.abs(sw_h - target_h))])
                q = res125["qpos"][best_k + 1]
                sl, sr = tel_125["sole_mm"][best_k + 1]
                syl, syr = tel_125["sh_yaw_deg"][best_k + 1]
                el, er = tel_125["elb_deg"][best_k + 1]

            im_f = ImageOps.fit(view.render(q, 180, distance=2.25, elevation=-4.0, z_look=0.80), (cell_w, cell_h - 24), Image.Resampling.LANCZOS)
            im_s = ImageOps.fit(view.render(q, 90, distance=2.25, elevation=-4.0, z_look=0.80), (cell_w, cell_h - 24), Image.Resampling.LANCZOS)
            canvas.paste(im_f, (cx, ry))
            canvas.paste(im_s, (cx + cell_w + 2, ry))
            draw.rectangle((cx, ry + cell_h - 24, cx + pair_w, ry + cell_h), fill="#0e181d")
            draw.text(
                (cx + 8, ry + cell_h - 21),
                f"离地 {max(sl, sr):4.1f}mm | |肩偏| {max(abs(syl), abs(syr)):4.1f}° | 肘 {el:.0f}/{er:.0f}°",
                fill=WHITE, font=f_small,
            )

    canvas.save(out_path)
    print(f"[PNG] Saved {out_path.name} ({W}x{H}, {out_path.stat().st_size / 1e6:.2f} MB)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--winner", required=True, help="最佳检查点名称，如 step-003000")
    parser.add_argument("--runner-up", required=True, help="次佳检查点名称，如 step-001000")
    parser.add_argument("--sheet-rows", nargs="+", required=True, help="抽帧对比图的 4 行标签")
    parser.add_argument("--only-sheet", action="store_true")
    parser.add_argument("--skip-sheet", action="store_true")
    parser.add_argument("--skip-compare", action="store_true")
    parser.add_argument("--skip-slow", action="store_true")
    args = parser.parse_args()

    out_dir = EVAL_DIR / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model, c, feet = gait.scene()
    names = c.layout["joint_names"]
    geo = Geometry(names)
    mapping = np.r_[np.arange(7), c.qpos]
    view = MultiView(model, width=480, height=450)

    try:
        if not args.skip_sheet:
            render_contact_sheet(
                model, c, feet, view, geo, names, mapping,
                args.sheet_rows,
                EVAL_DIR / "优化前后姿态对比抽帧.png",
            )
        if args.only_sheet:
            return

        # 1. Synchronized before-vs-after comparison video (slow-0)
        if not args.skip_compare:
            render_comparison_video(
                view, geo, names, mapping,
                ["parent-1k", args.runner_up, args.winner],
                out_dir / f"优化前后对比_父1k_vs_{args.runner_up}_{args.winner}.mp4",
            )

        # 2. Winner slow-walk 3-view showcase
        if not args.skip_slow:
            with np.load(slow_npz_of(args.winner)) as z:
                sq, sv, sc, sp = z["qpos"].copy(), z["velocity"].copy(), z["commands"].copy(), z["phase"].copy()
            render_three_view_video(
                view, geo, names, mapping,
                out_dir / f"{args.winner}_逐档慢走与停稳.mp4",
                f"G1 背包速度模型 {args.winner} — 0.50→0.10 m/s 逐档慢走与停稳",
                "开环纯速度指令（无位置闭环）| 重点展示：自然反相摆臂、极低速抬脚离地、直腿稳定停稳",
                sq, sv, sc, sp,
            )

        # 3. Winner omnidirectional + multi-speed continuous showcase
        sess = ReferenceEvaluator(onnx.load(str(ckpt_path_of(args.winner) / "policy_velocity.onnx")))
        omni_segs = [
            (1.2, [0.0, 0.0, 0.0], "站立准备"),
            (1.0, [0.15, 0.0, 0.0], "极低速起步"),
            (3.5, [0.15, 0.0, 0.0], "极低速 0.15 m/s"),
            (1.0, [0.30, 0.0, 0.0], "升速至 0.30"),
            (3.5, [0.30, 0.0, 0.0], "常速慢走 0.30 m/s"),
            (1.2, [0.75, 0.0, 0.0], "加速至 0.75"),
            (3.5, [0.75, 0.0, 0.0], "快走 0.75 m/s"),
            (1.2, [1.25, 0.0, 0.0], "加速至 1.25"),
            (3.5, [1.25, 0.0, 0.0], "高速快步 1.25 m/s"),
            (1.8, [0.0, 0.0, 0.0], "减速停车"),
            (2.0, [0.0, 0.0, 0.0], "停稳站立"),
            (1.0, [-0.30, 0.0, 0.0], "倒退起步"),
            (3.5, [-0.30, 0.0, 0.0], "后退 -0.30 m/s"),
            (1.0, [0.0, 0.30, 0.0], "切换左横移"),
            (3.5, [0.0, 0.30, 0.0], "左横移 +0.30 m/s"),
            (1.2, [0.0, -0.30, 0.0], "切换右横移"),
            (3.5, [0.0, -0.30, 0.0], "右横移 -0.30 m/s"),
            (1.0, [0.0, 0.0, 0.50], "切换原地左转"),
            (3.5, [0.0, 0.0, 0.50], "原地左转 +0.50 rad/s"),
            (1.2, [0.0, 0.0, -0.50], "切换原地右转"),
            (3.5, [0.0, 0.0, -0.50], "原地右转 -0.50 rad/s"),
            (1.2, [0.0, 0.0, 0.0], "减速停稳"),
            (2.5, [0.0, 0.0, 0.0], "最终停稳"),
        ]
        omni_g, omni_l = build_segments(omni_segs)
        omni_res = run_schedule(model, c, feet, sess, omni_g)
        assert not omni_res["fell"], f"{args.winner} fell during omni showcase!"
        np.savez_compressed(out_dir / f"{args.winner}_omni.npz", **omni_res, commands=omni_g, phase=omni_l)
        render_three_view_video(
            view, geo, names, mapping,
            out_dir / f"{args.winner}_全向多速连续演示.mp4",
            f"G1 背包速度模型 {args.winner} — 0.15~1.25 m/s 多速 + 全向连续演示",
            "顺序：极低速 → 慢走 → 快走 → 高速 → 停稳 → 倒退 → 左/右横移 → 左/右原地转向 → 停稳",
            omni_res["qpos"], omni_res["velocity"], omni_g, omni_l,
        )

        # 4. Winner high-speed sprint (1.25 -> 2.00 m/s) + multi-direction push recovery showcase
        dyn_segs = [
            (1.0, [0.0, 0.0, 0.0], "站立准备"),
            (1.5, [1.25, 0.0, 0.0], "高速加速"),
            (3.5, [1.25, 0.0, 0.0], "高速 1.25 m/s"),
            (1.2, [2.00, 0.0, 0.0], "冲刺加速"),
            (3.5, [2.00, 0.0, 0.0], "满速冲刺 2.00 m/s"),
            (2.0, [0.30, 0.0, 0.0], "减速至 0.30 巡航"),
            (12.5, [0.30, 0.0, 0.0], "0.30 m/s 巡航抗推冲击测试"),
            (1.5, [0.0, 0.0, 0.0], "减速停稳"),
            (2.5, [0.0, 0.0, 0.0], "最终停稳"),
        ]
        dyn_g, dyn_l = build_segments(dyn_segs)
        # Push ticks during the 12.5s cruise (starts at 12.7s -> tick 635)
        pushes = [
            (round(14.5 * FPS), (0.0, 0.50)),
            (round(18.5 * FPS), (0.0, -0.50)),
            (round(22.5 * FPS), (0.40, 0.0)),
        ]
        banners = [
            (round(14.5 * FPS), round(16.0 * FPS), "冲击！左侧推 +0.50 m/s"),
            (round(18.5 * FPS), round(20.0 * FPS), "冲击！右侧推 -0.50 m/s"),
            (round(22.5 * FPS), round(24.0 * FPS), "冲击！前向推 +0.40 m/s"),
        ]
        dyn_res = run_schedule(model, c, feet, sess, dyn_g, pushes=pushes)
        assert not dyn_res["fell"], f"{args.winner} fell during sprint+push showcase!"
        np.savez_compressed(out_dir / f"{args.winner}_sprint_push.npz", **dyn_res, commands=dyn_g, phase=dyn_l)
        render_three_view_video(
            view, geo, names, mapping,
            out_dir / f"{args.winner}_高速冲刺与抗推冲击演示.mp4",
            f"G1 背包速度模型 {args.winner} — 1.25~2.00 m/s 高速冲刺 + 强抗推恢复",
            "验证高速段摆臂对称防拧肩，以及巡航中承受 ±0.50 m/s 侧推与 +0.40 m/s 前推冲击的恢复能力",
            dyn_res["qpos"], dyn_res["velocity"], dyn_g, dyn_l,
            push_banners=banners,
        )
    finally:
        view.close()
    print(f"All rendering completed in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
