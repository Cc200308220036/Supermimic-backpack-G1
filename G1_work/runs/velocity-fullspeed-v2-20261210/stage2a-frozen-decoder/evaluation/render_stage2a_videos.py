"""为阶段 2A 冠军权重 step-015000 并行录制 4 条高清演示与同步对比视频：
1. step-015000_全速域连续加速演示_0.10-2.00.mp4  (一镜到底 0.10 -> 0.20 -> 0.30 -> 0.50 -> 0.75 -> 1.25 -> 2.00 -> 停稳)
2. step-015000_逐档慢走与停稳.mp4               (0.50 -> 0.40 -> 0.30 -> 0.20 -> 0.10 -> 停稳)
3. step-015000_全向机动与抗推冲击演示.mp4         (倒退/横移/转向 + 0.30 巡航 ±0.50 侧推 & +0.40 前推)
4. 全速域同步对比_base000250_vs_arm1500_vs_2A15000.mp4 (三列同步：0.30 -> 0.75 -> 1.25 -> 2.00 -> 停稳)
"""
import concurrent.futures
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/palm-comparison")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/slow-walk-finetune")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/arm-swing-lift-1000-3000/evaluation")

import render_videos as rv  # noqa: E402
from evaluate import DT, FPS  # noqa: E402
from prepare_slow_walk import Geometry, gait  # noqa: E402
from record import font  # noqa: E402

S2A = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-fullspeed-v2-20261210/stage2a-frozen-decoder")
EVAL_DIR = S2A / "evaluation"
OUT_DIR = EVAL_DIR / "videos"
CKPT_15K = next(S2A.glob("logs/SuperMimic-GenCoord-G1/*/checkpoints")) / "step-015000"
BASE_250 = Path("/home/jeir/cyw/SuperMimic_ws/checkpoint_test/velocity-step-000250")
ARM_1500 = next(
    Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/arm-swing-lift-1000-3000")
    .glob("logs/SuperMimic-GenCoord-G1/*/checkpoints")
) / "step-001500"


def render_three_view_v2(
    view, geo, names, mapping, out_path, title, subtitle, qpos, velocity, commands, labels, *, push_banners=None
):
    """1440x574 三视角（正面 + 左前45° + 侧面）高清视频，25 fps，HUD 含骨盆高度/离地/肘角/肩偏航。"""
    W, H = 1440, 574
    top_h, bot_h = 56, 68
    img_h = H - top_h - bot_h  # 450
    col_w = W // 3  # 480

    f_title = font(21, True)
    f_tag = font(15, True)
    f_hud = font(16, True)
    f_small = font(14, False)

    tel = rv.compute_frame_telemetry(geo, names, mapping, qpos)
    n_ticks = len(velocity)
    v_smooth = np.column_stack([
        uniform_filter1d(velocity[:, i], FPS // 2, mode="nearest") if n_ticks >= 2 else velocity[:, i]
        for i in range(3)
    ])
    push_banners = push_banners or []

    proc, tmp = rv.open_ffmpeg(out_path, W, H, fps=25)
    try:
        for i in range(0, n_ticks, 2):
            canvas = Image.new("RGB", (W, H), rv.BG)
            draw = ImageDraw.Draw(canvas)
            q = qpos[min(i + 1, len(qpos) - 1)]

            draw.text((18, 12), title, fill=rv.WHITE, font=f_title)
            draw.text((18, 37), subtitle, fill=rv.MUTED, font=f_small)

            phase_txt = str(labels[min(i, len(labels) - 1)])
            draw.text((W - 18, 12), f"{phase_txt}   t = {i * DT:05.2f} s", fill=rv.ACCENT, font=f_title, anchor="rt")
            cmd = commands[min(i, len(commands) - 1)]
            vs = v_smooth[min(i, n_ticks - 1)]
            draw.text(
                (W - 18, 38),
                f"指令 vx={cmd[0]:+.2f} vy={cmd[1]:+.2f} wz={cmd[2]:+.2f}  |  实测 vx={vs[0]:+.2f} vy={vs[1]:+.2f} wz={vs[2]:+.2f}",
                fill=rv.WHITE, font=f_small, anchor="rt",
            )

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
                if col_i > 0:
                    draw.line((x0, top_h, x0, top_h + img_h), fill="#2c444e", width=2)
                draw.rectangle((x0 + 8, top_h + 8, x0 + 188, top_h + 32), fill="#132026")
                draw.text((x0 + 16, top_h + 11), vname, fill=rv.WHITE, font=f_tag)

            for p_start, p_end, p_label in push_banners:
                if p_start <= i <= p_end:
                    bx0, by0, bx1, by1 = W // 2 - 220, top_h + 14, W // 2 + 220, top_h + 52
                    draw.rectangle((bx0, by0, bx1, by1), fill="#c0392b", outline="#ffbe76", width=2)
                    draw.text((W // 2, top_h + 33), p_label, fill=rv.WHITE, font=f_title, anchor="mm")

            draw.rectangle((0, top_h + img_h, W, H), fill=rv.PANEL_BG)
            draw.line((0, top_h + img_h, W, top_h + img_h), fill="#2e4a56", width=2)
            idx_t = min(i + 1, len(tel["sole_mm"]) - 1)
            sl, sr = tel["sole_mm"][idx_t]
            syl, syr = tel["sh_yaw_deg"][idx_t]
            el, er = tel["elb_deg"][idx_t]
            pz = float(q[2])

            y1 = top_h + img_h + 10
            y2 = top_h + img_h + 38
            draw.text((18, y1), f"骨盆高 {pz:.3f} m", fill=rv.WHITE, font=f_hud)
            draw.text((205, y1), f"足离地 左{sl:4.1f} / 右{sr:4.1f} mm", fill=rv.ACCENT, font=f_hud)
            draw.text((535, y1), f"肩偏航 左{syl:+5.1f}° / 右{syr:+5.1f}°", fill=rv.CYAN, font=f_hud)
            draw.text((895, y1), f"肘角 左{el:+5.1f}° / 右{er:+5.1f}°", fill=rv.AMBER, font=f_hud)
            draw.text((1235, y1), f"左右肘差 {abs(el - er):4.1f}°", fill=rv.MUTED, font=f_hud)

            px0, px1 = 18, W - 18
            py = y2 + 12
            draw.rectangle((px0, py - 4, px1, py + 4), fill="#2b424c")
            frac = i / max(1, n_ticks - 1)
            draw.rectangle((px0, py - 4, int(px0 + (px1 - px0) * frac), py + 4), fill=rv.ACCENT)

            proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed for {out_path}")
    tmp.replace(out_path)
    print(f"[VIDEO] Saved {out_path.name} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)


def job_fullspeed():
    model, c, feet = gait.scene()
    names = c.layout["joint_names"]
    geo = Geometry(names)
    mapping = np.r_[np.arange(7), c.qpos]
    sess = ReferenceEvaluator(onnx.load(str(CKPT_15K / "policy_velocity.onnx")))
    segs = [
        (1.2, [0.0, 0.0, 0.0], "站立准备"),
        (1.0, [0.10, 0.0, 0.0], "起步至 0.10"),
        (3.5, [0.10, 0.0, 0.0], "极低速 0.10 m/s"),
        (1.0, [0.20, 0.0, 0.0], "升速至 0.20"),
        (3.5, [0.20, 0.0, 0.0], "低速 0.20 m/s"),
        (1.0, [0.30, 0.0, 0.0], "升速至 0.30"),
        (4.0, [0.30, 0.0, 0.0], "慢走 0.30 m/s"),
        (1.2, [0.50, 0.0, 0.0], "升速至 0.50"),
        (4.0, [0.50, 0.0, 0.0], "常规走 0.50 m/s"),
        (1.2, [0.75, 0.0, 0.0], "加速至 0.75"),
        (4.0, [0.75, 0.0, 0.0], "快走 0.75 m/s"),
        (1.5, [1.25, 0.0, 0.0], "加速至 1.25"),
        (4.5, [1.25, 0.0, 0.0], "直立慢跑 1.25 m/s"),
        (1.5, [2.00, 0.0, 0.0], "冲刺至 2.00"),
        (4.5, [2.00, 0.0, 0.0], "满速奔跑 2.00 m/s"),
        (2.5, [0.0, 0.0, 0.0], "减速停车"),
        (2.5, [0.0, 0.0, 0.0], "最终停稳"),
    ]
    g, l = rv.build_segments(segs)
    res = rv.run_schedule(model, c, feet, sess, g)
    assert not res["fell"], "step-015000 fell in fullspeed!"
    view = rv.MultiView(model, width=480, height=450)
    try:
        render_three_view_v2(
            view, geo, names, mapping,
            OUT_DIR / "step-015000_全速域连续加速演示_0.10-2.00.mp4",
            "阶段 2A 冠军 step-015000 — 0.10→2.00 m/s 全速域连续加速演示",
            "冻结 shared_decoder 15,000 轮 | 开环纯速度指令 | 重点观摩：全速域直立度、走→跑无缝切换与摆臂动态",
            res["qpos"], res["velocity"], g, l,
        )
    finally:
        view.close()
    return "fullspeed_ok"


def job_slow():
    model, c, feet = gait.scene()
    names = c.layout["joint_names"]
    geo = Geometry(names)
    mapping = np.r_[np.arange(7), c.qpos]
    with np.load(EVAL_DIR / "step-015000/slow-0.npz") as z:
        sq, sv, sc, sp = z["qpos"].copy(), z["velocity"].copy(), z["commands"].copy(), z["phase"].copy()
    view = rv.MultiView(model, width=480, height=450)
    try:
        render_three_view_v2(
            view, geo, names, mapping,
            OUT_DIR / "step-015000_逐档慢走与停稳.mp4",
            "阶段 2A 冠军 step-015000 — 0.50→0.10 m/s 逐档慢走与停稳",
            "开环纯速度指令 | 重点观摩：零 O 型腿/直腿步态、抬脚清晰度、低速偏慢死区与停稳状态",
            sq, sv, sc, sp,
        )
    finally:
        view.close()
    return "slow_ok"


def job_omni_push():
    model, c, feet = gait.scene()
    names = c.layout["joint_names"]
    geo = Geometry(names)
    mapping = np.r_[np.arange(7), c.qpos]
    sess = ReferenceEvaluator(onnx.load(str(CKPT_15K / "policy_velocity.onnx")))
    segs = [
        (1.0, [0.0, 0.0, 0.0], "站立准备"),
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
        (1.2, [0.30, 0.0, 0.0], "切回 0.30 前进巡航"),
        (12.5, [0.30, 0.0, 0.0], "0.30 巡航抗推冲击测试"),
        (1.5, [0.0, 0.0, 0.0], "减速停稳"),
        (2.5, [0.0, 0.0, 0.0], "最终停稳"),
    ]
    g, l = rv.build_segments(segs)
    # 12.5s cruise starts at t = 25.1s
    pushes = [
        (round(27.0 * FPS), (0.0, 0.50)),
        (round(31.0 * FPS), (0.0, -0.50)),
        (round(35.0 * FPS), (0.40, 0.0)),
    ]
    banners = [
        (round(27.0 * FPS), round(28.5 * FPS), "冲击！左侧推 +0.50 m/s"),
        (round(31.0 * FPS), round(32.5 * FPS), "冲击！右侧推 -0.50 m/s"),
        (round(35.0 * FPS), round(36.5 * FPS), "冲击！前向推 +0.40 m/s"),
    ]
    res = rv.run_schedule(model, c, feet, sess, g, pushes=pushes)
    assert not res["fell"], "step-015000 fell in omni_push!"
    view = rv.MultiView(model, width=480, height=450)
    try:
        render_three_view_v2(
            view, geo, names, mapping,
            OUT_DIR / "step-015000_全向机动与抗推冲击演示.mp4",
            "阶段 2A 冠军 step-015000 — 全向机动 + 强抗推冲击恢复",
            "倒退 / 左右横移 / 左右原地转向 → 0.30 m/s 巡航承受 ±0.50 m/s 侧推与 +0.40 m/s 前推冲击",
            res["qpos"], res["velocity"], g, l,
            push_banners=banners,
        )
    finally:
        view.close()
    return "omni_push_ok"


def job_compare():
    model, c, feet = gait.scene()
    names = c.layout["joint_names"]
    geo = Geometry(names)
    mapping = np.r_[np.arange(7), c.qpos]
    l_kn, r_kn = c.qpos[names.index("left_knee_joint")], c.qpos[names.index("right_knee_joint")]

    segs = [
        (1.0, [0.0, 0.0, 0.0], "站立准备"),
        (1.2, [0.30, 0.0, 0.0], "加速至 0.30"),
        (4.0, [0.30, 0.0, 0.0], "慢走 0.30 m/s"),
        (1.2, [0.75, 0.0, 0.0], "加速至 0.75"),
        (4.0, [0.75, 0.0, 0.0], "快走 0.75 m/s"),
        (1.5, [1.25, 0.0, 0.0], "加速至 1.25"),
        (4.5, [1.25, 0.0, 0.0], "慢跑 1.25 m/s"),
        (1.5, [2.00, 0.0, 0.0], "冲刺至 2.00"),
        (4.5, [2.00, 0.0, 0.0], "高速跑 2.00 m/s"),
        (2.5, [0.0, 0.0, 0.0], "减速停稳"),
        (2.0, [0.0, 0.0, 0.0], "停稳站立"),
    ]
    g, l = rv.build_segments(segs)
    specs = [
        ("老高速标杆 base_000250", BASE_250, rv.AMBER),
        ("旧链路最佳姿 arm_1500", ARM_1500, rv.CORAL),
        ("新阶段2A step-015000", CKPT_15K, rv.ACCENT),
    ]
    traces, tels, vsmooths = [], [], []
    for nm, p, _ in specs:
        sess = ReferenceEvaluator(onnx.load(str(p / "policy_velocity.onnx")))
        res = rv.run_schedule(model, c, feet, sess, g)
        assert not res["fell"], f"{nm} fell in compare!"
        traces.append(res)
        tels.append(rv.compute_frame_telemetry(geo, names, mapping, res["qpos"]))
        vsmooths.append(uniform_filter1d(res["velocity"][:, 0], FPS // 2, mode="nearest"))

    col_w, row_h, top_h, mid_h, bot_h = 360, 310, 62, 28, 56
    W = col_w * 3  # 1080
    H = top_h + row_h + mid_h + row_h + bot_h  # 766
    f_title, f_col, f_small, f_hud = font(21, True), font(16, True), font(14, False), font(15, True)

    out_path = OUT_DIR / "全速域同步对比_base000250_vs_arm1500_vs_2A15000.mp4"
    n_ticks = min(len(tr["velocity"]) for tr in traces)
    view = rv.MultiView(model, width=480, height=450)
    proc, tmp = rv.open_ffmpeg(out_path, W, H, fps=25)
    try:
        for i in range(0, n_ticks, 2):
            canvas = Image.new("RGB", (W, H), rv.BG)
            draw = ImageDraw.Draw(canvas)
            draw.text((16, 8), "全速域动态姿态同步对比（0.30 → 0.75 → 1.25 → 2.00 m/s → 停稳）", fill=rv.WHITE, font=f_title)
            draw.text(
                (16, 36),
                f"当前阶段：{l[i]}   指令前速：{g[i, 0]:.2f} m/s   时间：{i * DT:05.2f} s",
                fill=rv.ACCENT, font=f_small,
            )
            for ci, ((dname, _, col_clr), tr, tel, vs) in enumerate(zip(specs, traces, tels, vsmooths)):
                x0 = ci * col_w
                q = tr["qpos"][min(i + 1, len(tr["qpos"]) - 1)]
                im_f = ImageOps.fit(view.render(q, 180, distance=2.22, elevation=-4.0, z_look=0.80), (col_w - 4, row_h), Image.Resampling.LANCZOS)
                canvas.paste(im_f, (x0 + 2, top_h))
                draw.rectangle((x0 + 2, top_h + row_h, x0 + col_w - 2, top_h + row_h + mid_h), fill=rv.PANEL_BG)
                draw.text((x0 + 10, top_h + row_h + 4), f"{dname}  实速 {vs[i]:.2f}", fill=col_clr, font=f_col)
                im_s = ImageOps.fit(view.render(q, 90, distance=2.18, elevation=-4.0, z_look=0.80), (col_w - 4, row_h), Image.Resampling.LANCZOS)
                canvas.paste(im_s, (x0 + 2, top_h + row_h + mid_h))

                draw.rectangle((x0 + 8, top_h + 6, x0 + 54, top_h + 26), fill="#132026")
                draw.text((x0 + 14, top_h + 8), "正面", fill=rv.WHITE, font=f_small)
                draw.rectangle((x0 + 8, top_h + row_h + mid_h + 6, x0 + 54, top_h + row_h + mid_h + 26), fill="#132026")
                draw.text((x0 + 14, top_h + row_h + mid_h + 8), "侧面", fill=rv.WHITE, font=f_small)

                by = top_h + row_h * 2 + mid_h + 6
                idx_t = min(i + 1, len(tel["sole_mm"]) - 1)
                pz = float(q[2])
                kn_min = min(np.degrees(q[l_kn]), np.degrees(q[r_kn]))
                el, er = tel["elb_deg"][idx_t]
                draw.text((x0 + 10, by), f"骨盆高 {pz:.3f}m | 支撑膝~{kn_min:4.1f}°", fill=col_clr, font=f_hud)
                draw.text((x0 + 10, by + 24), f"肘角 左{el:+5.1f}° / 右{er:+5.1f}° (差{abs(el-er):4.1f}°)", fill=rv.MUTED, font=f_small)
            proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        view.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed for {out_path}")
    tmp.replace(out_path)
    print(f"[VIDEO] Saved {out_path.name} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return "compare_ok"


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [job_fullspeed, job_slow, job_omni_push, job_compare]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fn) for fn in jobs]
        for fut in concurrent.futures.as_completed(futs):
            print("[JOB DONE]", fut.result(), flush=True)
    print(f"All 4 videos rendered in {time.time() - t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
