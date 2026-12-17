"""使用原生 MuJoCo 物理与离线 EGL 渲染录制双模型同步对比视频：
- 左列：上轮 fluid_1k (refine-fluid-arms-lowside-5k/step-001000)
- 右列：新冠军 natural_20k (unified-084000-clean-natural-512-20261216/step-020000)
- 上排：正前偏角跟踪视角（一眼看清腰部左右晃动、双肩外展内扣与腿型）
- 下排：纯侧面跟踪视角（一眼看清摆臂幅度、肘部屈伸、手腕姿态与步态）
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["MUJOCO_GL"] = "egl"

sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/supermimic-main/src")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/mjlab_research/src")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from deploy.native_velocity import load_session
from deploy.run_motion import rotation

RUNTIME = Path("/home/jeir/cyw/SuperMimic_ws/G1_work")
BASE_CKPT = RUNTIME / "runs/bones-seed-backpack-ground-2cm-32000/formal-motion-velocity-50000-retry/checkpoints/iter-049999"
CKPT_LEFT = RUNTIME / "runs/unified-084000-clean-omni-512-20261215/refine-fluid-arms-lowside-5k/logs/SuperMimic-GenCoord-G1/2026-12-15_22-16-25/checkpoints/step-001000"
CKPT_RIGHT = RUNTIME / "runs/unified-084000-clean-natural-512-20261216/logs/SuperMimic-GenCoord-G1/2026-12-16_09-50-28/checkpoints/step-020000"
OUT_VIDEO = RUNTIME / "runs/unified-084000-clean-natural-512-20261216/evaluation/对比视频_fluid1k_vs_natural20k.mp4"

# (中文标题, 英文标签, 目标指令 [vx, vy, wz], 站立s, 恒速s, 停稳s)
SEGMENTS = [
    ("1/8 · 低速漫步", "Slow Walk +0.20 m/s", [0.20, 0.0, 0.0], 0.5, 4.0, 1.0),
    ("2/8 · 常规慢走", "Walk +0.30 m/s", [0.30, 0.0, 0.0], 0.5, 4.5, 1.0),
    ("3/8 · 中速步行", "Brisk Walk +0.50 m/s", [0.50, 0.0, 0.0], 0.5, 4.5, 1.0),
    ("4/8 · 低速左侧移", "Low-Speed Side Left +0.20 m/s", [0.0, 0.20, 0.0], 0.5, 4.0, 1.0),
    ("5/8 · 常规右侧移", "Side Right -0.30 m/s", [0.0, -0.30, 0.0], 0.5, 4.0, 1.0),
    ("6/8 · 低速倒走", "Backward Walk -0.25 m/s", [-0.25, 0.0, 0.0], 0.5, 4.0, 1.0),
    ("7/8 · 原地转向", "In-Place Turn +0.50 rad/s", [0.0, 0.0, 0.50], 0.5, 3.5, 1.0),
    ("8/8 · 奔跑模式", "Running +1.25 m/s", [1.25, 0.0, 0.0], 0.5, 4.5, 1.2),
]

PANEL_W, PANEL_H = 640, 380
TOP_H = 54
COL_H = 38
HUD_H = 44
TOTAL_W = PANEL_W * 2
TOTAL_H = TOP_H + COL_H + PANEL_H * 2 + HUD_H
VIDEO_FPS = 25
CONTROL_HZ = 50
STRIDE = CONTROL_HZ // VIDEO_FPS  # 2

FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def load_font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def yaw_deg(quat: np.ndarray) -> float:
    rot = rotation(quat)
    return float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))


def make_camera(pos_xy: np.ndarray, heading_deg: float, rel_azimuth: float, elevation: float, distance: float):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [float(pos_xy[0]), float(pos_xy[1]), 0.72]
    cam.azimuth = (heading_deg + rel_azimuth) % 360.0
    cam.elevation = elevation
    cam.distance = distance
    return cam


def main():
    t0 = time.time()
    # Two independent native MuJoCo sessions with identical physics & standing start
    sess_l = load_session(BASE_CKPT, None, "cuda:0", [CKPT_LEFT], start_with_compare=True, compare_labels=["fluid_1k"])
    sess_r = load_session(BASE_CKPT, None, "cuda:0", [CKPT_RIGHT], start_with_compare=True, compare_labels=["natural_20k"])

    # Joint qpos indices for live telemetry
    names = sess_l.controller.layout["joint_names"]
    qpos_map = sess_l.controller.qpos
    def qidx(nm): return int(qpos_map[names.index(nm)])
    wy_i, wr_i = qidx("waist_yaw_joint"), qidx("waist_roll_joint")
    lsr_i, rsr_i = qidx("left_shoulder_roll_joint"), qidx("right_shoulder_roll_joint")
    le_i, re_i = qidx("left_elbow_joint"), qidx("right_elbow_joint")

    f_title = load_font(FONT_BOLD, 24)
    f_sub = load_font(FONT_REG, 19)
    f_col = load_font(FONT_BOLD, 19)
    f_hud = load_font(FONT_REG, 16)
    f_tag = load_font(FONT_BOLD, 15)

    OUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    tmp_video = OUT_VIDEO.with_suffix(".tmp.mp4")

    # Configure offscreen framebuffer size if needed
    for s in (sess_l, sess_r):
        s.model.vis.global_.offwidth = max(s.model.vis.global_.offwidth, PANEL_W)
        s.model.vis.global_.offheight = max(s.model.vis.global_.offheight, PANEL_H)

    rend_l = mujoco.Renderer(sess_l.model, height=PANEL_H, width=PANEL_W)
    rend_r = mujoco.Renderer(sess_r.model, height=PANEL_H, width=PANEL_W)

    ff_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{TOTAL_W}x{TOTAL_H}",
        "-pix_fmt", "rgb24",
        "-r", str(VIDEO_FPS),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-preset", "medium",
        "-crf", "19",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(tmp_video),
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    total_frames = 0
    elapsed_sim_s = 0.0

    try:
        for title_cn, title_en, cmd_vec, stand_s, cruise_s, stop_s in SEGMENTS:
            sess_l.reset()
            sess_r.reset()

            n_stand = round(stand_s * CONTROL_HZ)
            n_cruise = round(cruise_s * CONTROL_HZ)
            n_stop = round(stop_s * CONTROL_HZ)
            n_total = n_stand + n_cruise + n_stop

            # Smoothly track camera lookat & heading per model
            look_l = sess_l.data.qpos[:2].copy()
            look_r = sess_r.data.qpos[:2].copy()
            hd_l = yaw_deg(sess_l.data.qpos[3:7])
            hd_r = yaw_deg(sess_r.data.qpos[3:7])

            for tick in range(n_total):
                if tick < n_stand:
                    phase_txt = "站立准备"
                    tgt = [0.0, 0.0, 0.0]
                elif tick < n_stand + n_cruise:
                    phase_txt = "执行指令"
                    tgt = cmd_vec
                else:
                    phase_txt = "减速停稳"
                    tgt = [0.0, 0.0, 0.0]

                sess_l.command.set_target(tgt)
                sess_r.command.set_target(tgt)
                sess_l.step()
                sess_r.step()
                elapsed_sim_s += 1.0 / CONTROL_HZ

                # Low-pass smooth camera tracking
                look_l = 0.85 * look_l + 0.15 * sess_l.data.qpos[:2]
                look_r = 0.85 * look_r + 0.15 * sess_r.data.qpos[:2]
                # Keep camera heading smoothly aligned to robot (except during pure in-place turn: keep fixed so turning is obvious!)
                if abs(cmd_vec[2]) < 1e-6:
                    for is_l in (True, False):
                        cur = yaw_deg(sess_l.data.qpos[3:7] if is_l else sess_r.data.qpos[3:7])
                        prev = hd_l if is_l else hd_r
                        diff = ((cur - prev + 180.0) % 360.0) - 180.0
                        nxt = prev + 0.08 * diff
                        if is_l:
                            hd_l = nxt
                        else:
                            hd_r = nxt

                if tick % STRIDE != 0:
                    continue

                # Render 4 native MuJoCo views: Top = Front-3/4 (azimuth +160°), Bottom = Side (azimuth +90°)
                cam_l_front = make_camera(look_l, hd_l, rel_azimuth=160.0, elevation=-10.0, distance=2.35)
                cam_r_front = make_camera(look_r, hd_r, rel_azimuth=160.0, elevation=-10.0, distance=2.35)
                cam_l_side = make_camera(look_l, hd_l, rel_azimuth=90.0, elevation=-8.0, distance=2.45)
                cam_r_side = make_camera(look_r, hd_r, rel_azimuth=90.0, elevation=-8.0, distance=2.45)

                rend_l.update_scene(sess_l.data, camera=cam_l_front)
                img_lf = rend_l.render()
                rend_r.update_scene(sess_r.data, camera=cam_r_front)
                img_rf = rend_r.render()
                rend_l.update_scene(sess_l.data, camera=cam_l_side)
                img_ls = rend_l.render()
                rend_r.update_scene(sess_r.data, camera=cam_r_side)
                img_rs = rend_r.render()

                # Compose frame
                canvas = Image.new("RGB", (TOTAL_W, TOTAL_H), (18, 20, 26))
                canvas.paste(Image.fromarray(img_lf), (0, TOP_H + COL_H))
                canvas.paste(Image.fromarray(img_rf), (PANEL_W, TOP_H + COL_H))
                canvas.paste(Image.fromarray(img_ls), (0, TOP_H + COL_H + PANEL_H))
                canvas.paste(Image.fromarray(img_rs), (PANEL_W, TOP_H + COL_H + PANEL_H))

                draw = ImageDraw.Draw(canvas)
                # Top title bar
                draw.rectangle([0, 0, TOTAL_W, TOP_H], fill=(22, 26, 34))
                draw.text((18, 12), f"{title_cn}  ({title_en})", fill=(245, 248, 255), font=f_title)
                cmd_str = f"[{phase_txt}]  目标指令: vx={tgt[0]:+.2f}  vy={tgt[1]:+.2f}  wz={tgt[2]:+.2f}   |   t={elapsed_sim_s:04.1f}s"
                draw.text((TOTAL_W - 600, 15), cmd_str, fill=(130, 215, 255), font=f_sub)

                # Column headers
                draw.rectangle([0, TOP_H, PANEL_W, TOP_H + COL_H], fill=(55, 42, 24))
                draw.rectangle([PANEL_W, TOP_H, TOTAL_W, TOP_H + COL_H], fill=(22, 54, 42))
                draw.text((18, TOP_H + 6), "左 · 上轮 fluid_1k（step-001000 · 晃腰/低速臂偏紧）", fill=(255, 215, 140), font=f_col)
                draw.text((PANEL_W + 18, TOP_H + 6), "右 · 新冠军 natural_20k（step-020000 · 稳腰/自然臂/零死区）", fill=(140, 255, 200), font=f_col)

                # Subtle divider lines & viewport badges
                draw.line([(PANEL_W, TOP_H), (PANEL_W, TOTAL_H)], fill=(90, 98, 115), width=2)
                draw.line([(0, TOP_H + COL_H + PANEL_H), (TOTAL_W, TOP_H + COL_H + PANEL_H)], fill=(90, 98, 115), width=2)
                for x0 in (0, PANEL_W):
                    draw.rectangle([x0 + 10, TOP_H + COL_H + 8, x0 + 182, TOP_H + COL_H + 32], fill=(20, 24, 32))
                    draw.text((x0 + 18, TOP_H + COL_H + 10), "正前偏角（看腰/肩/腿）", fill=(230, 235, 245), font=f_tag)
                    y_s = TOP_H + COL_H + PANEL_H
                    draw.rectangle([x0 + 10, y_s + 8, x0 + 182, y_s + 32], fill=(20, 24, 32))
                    draw.text((x0 + 18, y_s + 10), "纯侧视角（看摆臂/肘）", fill=(230, 235, 245), font=f_tag)

                # Bottom telemetry HUD for each model
                y_hud = TOP_H + COL_H + PANEL_H * 2
                draw.rectangle([0, y_hud, TOTAL_W, TOTAL_H], fill=(22, 26, 34))
                for x0, sess, col_accent in ((14, sess_l, (255, 215, 140)), (PANEL_W + 14, sess_r, (140, 255, 200))):
                    v = sess.velocity()
                    q = sess.data.qpos
                    wr_d, wy_d = np.degrees(q[wr_i]), np.degrees(q[wy_i])
                    lsr_d, rsr_d = np.degrees(q[lsr_i]), np.degrees(q[rsr_i])
                    le_d, re_d = np.degrees(q[le_i]), np.degrees(q[re_i])
                    hud_txt = (
                        f"实速({v[0]:+.2f},{v[1]:+.2f},{v[2]:+.2f}) | "
                        f"腰 roll={wr_d:+4.1f}° yaw={wy_d:+4.1f}° | "
                        f"肩展({lsr_d:+4.0f},{rsr_d:+4.0f})° 肘({le_d:+4.0f},{re_d:+4.0f})°"
                    )
                    draw.text((x0, y_hud + 11), hud_txt, fill=col_accent, font=f_hud)

                proc.stdin.write(np.asarray(canvas, dtype=np.uint8).tobytes())
                total_frames += 1

            print(f"[SEG DONE] {title_cn} (frames={total_frames})", flush=True)

        proc.stdin.close()
        stderr = proc.stderr.read().decode(errors="ignore")
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}):\n{stderr[-1000:]}")
        tmp_video.rename(OUT_VIDEO)
        print(f"Saved -> {OUT_VIDEO} ({total_frames} frames, {total_frames/VIDEO_FPS:.1f}s, {OUT_VIDEO.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s")
    finally:
        rend_l.close()
        rend_r.close()


if __name__ == "__main__":
    main()
