"""离线 MuJoCo 录制 old_084000 (原软 PD) vs step-012500 (新甜点硬 PD) 按键动作同步对比视频。

输出布局 (1280 x 896, 25fps H.264)：
  - 左列：old_084000（原 084000 底座，软 PD：肩肘 14.25/0.91，腰 28.5/1.81）
  - 右列：step-012500（方案 B 新冠军底座，甜点硬 PD：肩肘 28.0/2.3，腰 45.0/3.2）
  - 上排：右前 3/4 全景视角（看走近、停步、整机姿态与按钮触发）
  - 下排：纯右侧近景特写（紧盯右臂按键轨迹、高频抖动、按钮压入行程与腰部俯仰反弹）
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["MUJOCO_GL"] = "egl"

EXP_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
WS = EXP_DIR.parent
G1_WORK = WS / "G1_work"

for p in (
    str(EXP_DIR / "src"),
    str(WS / "official-upstream/mjlab_research/src"),
    str(G1_WORK),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from deploy.play_official_comparison import RUN  # noqa: E402
from evaluation import click_wall_button as click  # noqa: E402
from evaluation import visual_wall_buttons as visual  # noqa: E402
from evaluation.reference_walk import WalkingLibrary  # noqa: E402
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor  # noqa: E402
from supermimic.tasks.robust_base import load_robust_base_cfg  # noqa: E402

DESIGN = load_robust_base_cfg(EXP_DIR / "design.json")
OLD_084000_ACTOR = (
    RUN / "official-motion-only-proprio10-encoder-fix-200000/checkpoints/iter-083999/actor.pt"
)
NEW_12500_ACTOR = (
    EXP_DIR / "logs/SuperMimic-GenCoord-G1/2026-12-16_23-40-24/checkpoints/step-012500/actor.pt"
)
OUT_VIDEO = EVAL_DIR / "对比视频_old084000_vs_step012500_按键.mp4"

# (中文标题, 场景名, 按钮高度m, 起始墙距m, 按钮横移m, 按钮刚度N/m, 是否加真机干摩擦)
SEGMENTS = [
    ("1/4 · 中键正中视觉按键 (标准 350N/m)", "middle", 0.85, 1.39, 0.0, 350.0, False),
    ("2/4 · 高键右偏 15cm 视觉按键 (偏位重算轨迹)", "high-right", 1.30, 1.39, 0.15, 350.0, False),
    ("3/4 · 低键正中下蹲按键 (全身协调与稳腰)", "low", 0.43, 1.39, 0.0, 350.0, False),
    ("4/4 · 硬按钮 + 真机干摩擦压力测试 (500N/m + 0.5Nm)", "middle-hard", 0.85, 1.39, 0.0, 500.0, True),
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

RIGHT_ARM_NAMES = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


def load_font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def apply_pd(model: mujoco.MjModel, c, use_stiff: bool, add_friction: bool) -> None:
    if not hasattr(c, "_orig_gainprm"):
        c._orig_gainprm = model.actuator_gainprm.copy()
        c._orig_biasprm = model.actuator_biasprm.copy()
        c._orig_fric = model.dof_frictionloss.copy()

    model.actuator_gainprm[:] = c._orig_gainprm
    model.actuator_biasprm[:] = c._orig_biasprm
    model.dof_frictionloss[:] = c._orig_fric

    if use_stiff:
        act_cfg = DESIGN["actuators"]
        for i in range(model.nu):
            act_name = model.actuator(i).name.removeprefix("robot/")
            for g in act_cfg.values():
                if not isinstance(g, dict) or "joint_patterns" not in g:
                    continue
                if any(re.fullmatch(pat, act_name) for pat in g["joint_patterns"]):
                    kp, kd = float(g["stiffness"]), float(g["damping"])
                    model.actuator_gainprm[i, 0] = kp
                    model.actuator_biasprm[i, 1] = -kp
                    model.actuator_biasprm[i, 2] = -kd
                    break

    if add_friction:
        for idx, jname in enumerate(c.layout["joint_names"]):
            dof = c.qvel[idx]
            if any(p in jname for p in ("shoulder", "elbow")):
                model.dof_frictionloss[dof] = 0.50
            elif "wrist" in jname:
                model.dof_frictionloss[dof] = 0.12
            else:
                model.dof_frictionloss[dof] = 0.15


def rollout_case(c, rep, refs, decimation, library, renderer, actor, weights_path, use_stiff, seg):
    _, case_name, height, distance, lateral, btn_stiff, add_fric = seg
    actor.load_state_dict(torch.load(weights_path, weights_only=True, map_location="cpu"), strict=True)
    c.session = actor

    btn_jnt_id = c.model.joint(click.BUTTON).id
    btn_qadr = int(c.model.jnt_qposadr[btn_jnt_id])
    c.model.jnt_stiffness[btn_jnt_id] = btn_stiff
    apply_pd(c.model, c, use_stiff=use_stiff, add_friction=add_fric)

    c.model.body(click.BUTTON).pos[1:] = [lateral, height]
    c.model.geom(click.BUTTON + "_mount").pos[1:] = [lateral, height]
    start = (click.WALL_X - distance, click.START[1])
    camera = visual.ButtonCamera(renderer, c.model)

    jnames = c.layout["joint_names"]
    wp_idx = jnames.index("waist_pitch_joint")
    rarm_idx = np.array([jnames.index(n) for n in RIGHT_ARM_NAMES])
    pad_ids = {c.model.geom(click.BUTTON).id: 0}
    hand_id = c.model.geom("robot/right_hand_collision").id
    wall_id = c.model.geom("wall").id

    steps = visual.episode_steps(
        c, rep, refs, decimation, library, camera, case_name, start, click.BUTTON,
        buttons=(click.BUTTON,), align_first=True,
    )

    qpos_list = []
    stage_list = []
    travel_mm_list = []
    force_n_list = []
    wp_deg_list = []
    wp_vel_dps_list = []
    ctrl_list = []

    try:
        while True:
            d, _rgb, _pixel, stage, _tgt = next(steps)
            qpos_list.append(d.qpos.copy())
            stage_list.append(stage)
            travel_mm_list.append(float(d.qpos[btn_qadr] * 1000.0))
            f, _o, _wf = visual.wall.contact_forces(c.model, d, pad_ids, hand_id, wall_id)
            force_n_list.append(float(f[0]))
            wp_deg_list.append(float(np.degrees(d.qpos[c.qpos[wp_idx]])))
            wp_vel_dps_list.append(float(np.degrees(d.qvel[c.qvel[wp_idx]])))
            ctrl_list.append(d.ctrl[c.ctrl].copy())
    except StopIteration as done:
        summary = dict(done.value)

    ctrls = np.asarray(ctrl_list)
    n = len(qpos_list)
    jerk_series = np.zeros(n)
    if n >= 3:
        d2 = np.diff(ctrls, n=2, axis=0)
        jerk_series[2:] = np.degrees(np.linalg.norm(d2, axis=1))
        # 5-frame rolling mean for readable live display
        kernel = np.ones(5) / 5.0
        jerk_smooth = np.convolve(jerk_series, kernel, mode="same")
    else:
        jerk_smooth = jerk_series

    press_mask = np.array([s == "按键" for s in stage_list], dtype=bool)
    press_ctrls = ctrls[press_mask]
    if len(press_ctrls) >= 4:
        d2p = np.diff(press_ctrls, n=2, axis=0)
        press_jerk = float(np.degrees(np.linalg.norm(d2p, axis=1).mean()))
        press_rarm_jerk = float(np.degrees(np.linalg.norm(d2p[:, rarm_idx], axis=1).mean()))
        press_wp_vel_peak = float(np.max(np.abs(np.asarray(wp_vel_dps_list)[press_mask])))
        press_wp_p2p = float(np.ptp(np.asarray(wp_deg_list)[press_mask]))
    else:
        press_jerk = press_rarm_jerk = press_wp_vel_peak = press_wp_p2p = 0.0

    summary.update(
        press_jerk_deg=press_jerk,
        press_rarm_jerk_deg=press_rarm_jerk,
        press_wp_vel_peak_dps=press_wp_vel_peak,
        press_wp_p2p_deg=press_wp_p2p,
    )
    return {
        "qpos": np.asarray(qpos_list),
        "stage": stage_list,
        "travel_mm": np.asarray(travel_mm_list),
        "force_n": np.asarray(force_n_list),
        "wp_deg": np.asarray(wp_deg_list),
        "wp_vel_dps": np.asarray(wp_vel_dps_list),
        "jerk_deg": jerk_smooth,
        "summary": summary,
    }


def make_cameras(qpos: np.ndarray, btn_pos: tuple[float, float, float]):
    rx, ry = float(qpos[0]), float(qpos[1])
    bx, by, bz = btn_pos

    # 上排：右前 3/4 全景（清楚看到机器人走近、伸右臂按红按钮、全身姿态）
    cam_wide = mujoco.MjvCamera()
    cam_wide.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_wide.lookat[:] = [0.5 * (rx + bx), 0.5 * (ry + by), 0.80]
    cam_wide.azimuth = 55.0
    cam_wide.elevation = -14.0
    cam_wide.distance = 2.35 + 0.55 * max(0.0, bx - rx - 0.5)

    # 下排：右侧近景特写（紧盯右臂、按钮行程、腰部俯仰）
    cam_close = mujoco.MjvCamera()
    cam_close.type = mujoco.mjtCamera.mjCAMERA_FREE
    mid_z = 0.5 * (0.85 + bz)
    cam_close.lookat[:] = [0.45 * rx + 0.55 * bx, 0.5 * (ry + by), mid_z]
    cam_close.azimuth = 86.0
    cam_close.elevation = -6.0
    cam_close.distance = 1.48
    return cam_wide, cam_close


def main():
    t0 = time.time()
    torch.set_num_threads(1)

    c, rep, refs, decimation = visual.wall.setup(click.click_scene)
    library = WalkingLibrary(c, RUN / "data/motions.jsonl")
    dimensions = SimpleNamespace(
        representation=rep,
        num_actions=len(c.qpos),
        num_goals=c.config["control"]["observation_widths"]["goal"],
    )
    cfg = SuperMimicRunnerCfg(actor_obs="proprio", history_length=10, slot_mix={"motion": 1.0, "velocity": 0.0})
    actor = build_actor(cfg, dimensions, "cpu").eval()
    actor.set_slot_mix({"motion": 1.0, "velocity": 0.0})

    # Phase 1: 先用视觉相机完成所有 4 场景 × 2 模型的真实闭环仿真采集
    recorded = []
    with mujoco.Renderer(c.model, visual.HEIGHT, visual.WIDTH) as vis_rend:
        for seg in SEGMENTS:
            print(f"[Sim] 采集场景: {seg[0]} ...", flush=True)
            rec_l = rollout_case(c, rep, refs, decimation, library, vis_rend, actor, OLD_084000_ACTOR, False, seg)
            rec_r = rollout_case(c, rep, refs, decimation, library, vis_rend, actor, NEW_12500_ACTOR, True, seg)
            sl, sr = rec_l["summary"], rec_r["summary"]
            print(
                f"   old_084000 : ok={sl['success']} peak={sl['peak_mm']:.1f}mm F={sl['peak_hand_force_n']:.1f}N "
                f"jerk={sl['press_jerk_deg']:.2f}° wpVel={sl['press_wp_vel_peak_dps']:.1f}°/s\n"
                f"   step-012500: ok={sr['success']} peak={sr['peak_mm']:.1f}mm F={sr['peak_hand_force_n']:.1f}N "
                f"jerk={sr['press_jerk_deg']:.2f}° wpVel={sr['press_wp_vel_peak_dps']:.1f}°/s",
                flush=True,
            )
            recorded.append((seg, rec_l, rec_r))

    # Phase 2: 离线双视角同步渲染合成 MP4
    c.model.vis.global_.offwidth = max(c.model.vis.global_.offwidth, PANEL_W)
    c.model.vis.global_.offheight = max(c.model.vis.global_.offheight, PANEL_H)
    d_vis = mujoco.MjData(c.model)
    opt = mujoco.MjvOption()

    f_title = load_font(FONT_BOLD, 23)
    f_sub = load_font(FONT_REG, 17)
    f_col = load_font(FONT_BOLD, 18)
    f_hud = load_font(FONT_REG, 15)
    f_tag = load_font(FONT_BOLD, 15)
    f_card_t = load_font(FONT_BOLD, 24)
    f_card = load_font(FONT_REG, 19)

    OUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    tmp_video = OUT_VIDEO.with_suffix(".tmp.mp4")

    ff_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{TOTAL_W}x{TOTAL_H}",
        "-pix_fmt", "rgb24",
        "-r", str(VIDEO_FPS),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "20",
        "-preset", "medium",
        "-movflags", "+faststart",
        str(tmp_video),
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    total_frames = 0
    with mujoco.Renderer(c.model, height=PANEL_H, width=PANEL_W) as ext_rend:
        for seg, rec_l, rec_r in recorded:
            title, _cname, height, _dist, lateral, _bstiff, _fric = seg
            c.model.body(click.BUTTON).pos[1:] = [lateral, height]
            c.model.geom(click.BUTTON + "_mount").pos[1:] = [lateral, height]
            btn_pos = (float(c.model.body(click.BUTTON).pos[0]), lateral, height)

            nl, nr = len(rec_l["qpos"]), len(rec_r["qpos"])
            n_max = max(nl, nr)

            # 找到各自进入按键的帧号，视频全程 25fps 播放，按键核心阶段保持原速方便细看
            for k in range(0, n_max, STRIDE):
                il = min(k, nl - 1)
                ir = min(k, nr - 1)

                # 渲染左侧两视角
                d_vis.qpos[:] = rec_l["qpos"][il]
                mujoco.mj_forward(c.model, d_vis)
                cam_lw, cam_lc = make_cameras(d_vis.qpos, btn_pos)
                ext_rend.update_scene(d_vis, camera=cam_lw, scene_option=opt)
                img_lw = ext_rend.render()
                ext_rend.update_scene(d_vis, camera=cam_lc, scene_option=opt)
                img_lc = ext_rend.render()

                # 渲染右侧两视角
                d_vis.qpos[:] = rec_r["qpos"][ir]
                mujoco.mj_forward(c.model, d_vis)
                cam_rw, cam_rc = make_cameras(d_vis.qpos, btn_pos)
                ext_rend.update_scene(d_vis, camera=cam_rw, scene_option=opt)
                img_rw = ext_rend.render()
                ext_rend.update_scene(d_vis, camera=cam_rc, scene_option=opt)
                img_rc = ext_rend.render()

                canvas = Image.new("RGB", (TOTAL_W, TOTAL_H), (18, 22, 28))
                draw = ImageDraw.Draw(canvas)

                # 顶栏
                draw.rectangle([0, 0, TOTAL_W, TOP_H], fill=(22, 28, 38))
                draw.text((18, 12), title, font=f_title, fill=(245, 248, 255))
                t_sec = k / CONTROL_HZ
                draw.text((TOTAL_W - 140, 16), f"t = {t_sec:5.2f} s", font=f_sub, fill=(180, 200, 225))

                # 列标题栏
                y_col = TOP_H
                draw.rectangle([0, y_col, PANEL_W - 1, y_col + COL_H], fill=(56, 36, 36))
                draw.rectangle([PANEL_W + 1, y_col, TOTAL_W, y_col + COL_H], fill=(26, 56, 42))
                draw.text((16, y_col + 8), "左：old_084000 (原软 PD · 臂14.25/0.91 腰28.5/1.81)", font=f_col, fill=(255, 205, 195))
                draw.text((PANEL_W + 16, y_col + 8), "右：step-012500 (新硬朗底座 · 臂28/2.3 腰45/3.2)", font=f_col, fill=(185, 255, 210))

                # 贴 4 块画面
                y1 = TOP_H + COL_H
                y2 = y1 + PANEL_H
                canvas.paste(Image.fromarray(img_lw), (0, y1))
                canvas.paste(Image.fromarray(img_rw), (PANEL_W, y1))
                canvas.paste(Image.fromarray(img_lc), (0, y2))
                canvas.paste(Image.fromarray(img_rc), (PANEL_W, y2))

                # 分隔线
                draw.line([(PANEL_W, TOP_H), (PANEL_W, TOTAL_H - HUD_H)], fill=(90, 105, 125), width=2)
                draw.line([(0, y2), (TOTAL_W, y2)], fill=(70, 85, 100), width=2)

                # 视角标签 + 阶段徽章
                for x0, rec, idx in ((0, rec_l, il), (PANEL_W, rec_r, ir)):
                    st = rec["stage"][idx]
                    tr = rec["travel_mm"][idx]
                    badge_col = (200, 65, 50) if st == "按键" else ((180, 130, 35) if st == "停步" else (45, 105, 175))
                    draw.rectangle([x0 + 10, y1 + 10, x0 + 195, y1 + 36], fill=(15, 20, 26))
                    draw.text((x0 + 16, y1 + 13), "3/4 全景视角", font=f_tag, fill=(220, 232, 245))
                    draw.rectangle([x0 + 120, y1 + 10, x0 + 195, y1 + 36], fill=badge_col)
                    draw.text((x0 + 132, y1 + 13), f"{st}", font=f_tag, fill=(255, 255, 255))

                    # 按键触发高亮提示
                    if tr >= 6.0:
                        draw.rectangle([x0 + PANEL_W - 145, y1 + 10, x0 + PANEL_W - 10, y1 + 36], fill=(30, 150, 75))
                        draw.text((x0 + PANEL_W - 135, y1 + 13), f"已触发 {tr:.1f}mm", font=f_tag, fill=(255, 255, 255))

                    draw.rectangle([x0 + 10, y2 + 10, x0 + 210, y2 + 36], fill=(15, 20, 26))
                    draw.text((x0 + 16, y2 + 13), "右侧近景特写（右臂/按钮/腰）", font=f_tag, fill=(220, 232, 245))

                # 底部实时 HUD 栏
                y_hud = TOTAL_H - HUD_H
                draw.rectangle([0, y_hud, TOTAL_W, TOTAL_H], fill=(20, 25, 34))
                hud_l = (
                    f"行程 {rec_l['travel_mm'][il]:4.1f}mm | 按力 {rec_l['force_n'][il]:4.1f}N | "
                    f"控制抖动 {rec_l['jerk_deg'][il]:4.1f}° | 腰俯仰 {rec_l['wp_deg'][il]:+5.1f}° ({rec_l['wp_vel_dps'][il]:+5.1f}°/s)"
                )
                hud_r = (
                    f"行程 {rec_r['travel_mm'][ir]:4.1f}mm | 按力 {rec_r['force_n'][ir]:4.1f}N | "
                    f"控制抖动 {rec_r['jerk_deg'][ir]:4.1f}° | 腰俯仰 {rec_r['wp_deg'][ir]:+5.1f}° ({rec_r['wp_vel_dps'][ir]:+5.1f}°/s)"
                )
                draw.text((14, y_hud + 12), hud_l, font=f_hud, fill=(255, 210, 200))
                draw.text((PANEL_W + 14, y_hud + 12), hud_r, font=f_hud, fill=(190, 255, 215))

                proc.stdin.write(np.asarray(canvas).tobytes())
                total_frames += 1

            # 每段结束加 1.6 秒小结对比卡（40 帧）
            sl, sr = rec_l["summary"], rec_r["summary"]
            card = Image.new("RGB", (TOTAL_W, TOTAL_H), (18, 24, 34))
            cd = ImageDraw.Draw(card)
            cd.rectangle([0, 0, TOTAL_W, 74], fill=(28, 38, 54))
            cd.text((36, 22), f"场景小结 · {title}", font=f_card_t, fill=(245, 250, 255))

            # 左卡片
            cd.rectangle([48, 120, PANEL_W - 24, TOTAL_H - 90], fill=(42, 30, 32), outline=(140, 80, 80), width=2)
            cd.text((76, 150), "old_084000 (原软 PD)", font=f_card_t, fill=(255, 195, 185))
            lines_l = [
                f"完成判定：{'通过 PASS' if sl['success'] else '失败 FAIL (' + sl['reason'] + ')'}",
                f"按钮最大行程：{sl['peak_mm']:.1f} mm",
                f"峰值按压力：{sl['peak_hand_force_n']:.1f} N",
                f"按键期控制抖动 (Jerk)：{sl['press_jerk_deg']:.2f}°",
                f"右臂控制抖动 (Jerk)：{sl['press_rarm_jerk_deg']:.2f}°",
                f"按键期腰俯仰峰速：{sl['press_wp_vel_peak_dps']:.1f} °/s",
                f"按键期腰俯仰摆幅：{sl['press_wp_p2p_deg']:.1f}°",
            ]
            for idx_l, ln in enumerate(lines_l):
                cd.text((76, 215 + idx_l * 56), ln, font=f_card, fill=(245, 230, 230))

            # 右卡片
            cd.rectangle([PANEL_W + 24, 120, TOTAL_W - 48, TOTAL_H - 90], fill=(24, 44, 36), outline=(70, 165, 115), width=2)
            cd.text((PANEL_W + 52, 150), "step-012500 (新甜点硬 PD)", font=f_card_t, fill=(175, 255, 205))
            dj = sr["press_jerk_deg"] - sl["press_jerk_deg"]
            dwv = sr["press_wp_vel_peak_dps"] - sl["press_wp_vel_peak_dps"]
            lines_r = [
                f"完成判定：{'通过 PASS' if sr['success'] else '失败 FAIL (' + sr['reason'] + ')'}",
                f"按钮最大行程：{sr['peak_mm']:.1f} mm",
                f"峰值按压力：{sr['peak_hand_force_n']:.1f} N  ({sr['peak_hand_force_n']-sl['peak_hand_force_n']:+.1f} N)",
                f"按键期控制抖动 (Jerk)：{sr['press_jerk_deg']:.2f}°  ({dj:+.2f}°)",
                f"右臂控制抖动 (Jerk)：{sr['press_rarm_jerk_deg']:.2f}°",
                f"按键期腰俯仰峰速：{sr['press_wp_vel_peak_dps']:.1f} °/s  ({dwv:+.1f} °/s)",
                f"按键期腰俯仰摆幅：{sr['press_wp_p2p_deg']:.1f}°",
            ]
            for idx_r, ln in enumerate(lines_r):
                cd.text((PANEL_W + 52, 215 + idx_r * 56), ln, font=f_card, fill=(225, 255, 235))

            card_bytes = np.asarray(card).tobytes()
            for _ in range(40):
                proc.stdin.write(card_bytes)
                total_frames += 1

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg 失败 (rc={rc}): {err[-500:]}")
    tmp_video.replace(OUT_VIDEO)
    dur = total_frames / VIDEO_FPS
    size_mb = OUT_VIDEO.stat().st_size / (1024 * 1024)
    print(f"[DONE] 视频录制完成: {OUT_VIDEO} ({dur:.1f}s, {size_mb:.2f} MB, 耗时 {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
