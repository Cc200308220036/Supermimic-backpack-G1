"""渲染阶段 2B 姿态与手臂自然度对比抽帧图：
7 行（base_000250 / 父本 2A-v2 step-015000 / 2B step-000500 / 001000 / 001500 / 002000 / 003000）
× 4 速档（0.30 / 0.50 / 1.25 / 2.00 m/s），每格左正面 + 右侧面，底栏标注实速、骨盆高、肩展、肘角与腕翻滚。
"""
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/palm-comparison")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/slow-walk-finetune")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/arm-swing-lift-1000-3000/evaluation")

import render_videos as rv  # noqa: E402
import run_stress_and_contact as mod  # noqa: E402
from record import font  # noqa: E402

ROOT = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-fullspeed-v2-20261210")
S2V2_15K = sorted((ROOT / "stage2a-v2-relaxed-arms").glob("logs/SuperMimic-GenCoord-G1/*/checkpoints"))[-1] / "step-015000"
S2B = ROOT / "stage2b-decoupled-refine"
CKPT_DIR = sorted(S2B.glob("logs/SuperMimic-GenCoord-G1/*/checkpoints"))[-1]


def main():
    rows = [
        ("老高速标杆\nbase_000250", Path("/home/jeir/cyw/SuperMimic_ws/checkpoint_test/velocity-step-000250"), rv.AMBER),
        ("父本 2A-v2\nstep-015000", S2V2_15K, rv.CORAL),
        ("阶段2B (轻触)\nstep-000500", CKPT_DIR / "step-000500", rv.WHITE),
        ("阶段2B (最直)\nstep-001000", CKPT_DIR / "step-001000", rv.CYAN),
        ("阶段2B (极准)\nstep-001500", CKPT_DIR / "step-001500", rv.CYAN),
        ("阶段2B (自然臂)\nstep-002000", CKPT_DIR / "step-002000", rv.ACCENT),
        ("阶段2B (终轮)\nstep-003000", CKPT_DIR / "step-003000", rv.AMBER),
    ]
    speeds = [
        ("0.30 m/s 慢走（大臂内收/躯干直立/右臂摆幅）", 0.30),
        ("0.50 m/s 常规走（肩展收紧/双臂自然摆动）", 0.50),
        ("1.25 m/s 慢跑（直立度/双肘对称/无碰撞）", 1.25),
        ("2.00 m/s 冲刺（跑姿双肘/手-胸与双手间距）", 2.00),
    ]

    model, c, feet = mod.gait.scene()
    names = c.layout["joint_names"]
    srl_i = c.qpos[names.index("left_shoulder_roll_joint")]
    srr_i = c.qpos[names.index("right_shoulder_roll_joint")]
    el_i = c.qpos[names.index("left_elbow_joint")]
    er_i = c.qpos[names.index("right_elbow_joint")]
    wrl_i = c.qpos[names.index("left_wrist_roll_joint")]
    wrr_i = c.qpos[names.index("right_wrist_roll_joint")]
    lk_i = c.qpos[names.index("left_knee_joint")]
    rk_i = c.qpos[names.index("right_knee_joint")]
    view = rv.MultiView(model, width=480, height=450)

    cell_w, cell_h = 215, 256
    row_lbl_w, top_h, col_hdr_h, pad = 176, 72, 34, 8
    pair_w = cell_w * 2 + 2
    W = row_lbl_w + len(speeds) * (pair_w + pad) + pad
    H = top_h + col_hdr_h + len(rows) * (cell_h + pad) + pad

    canvas = Image.new("RGB", (W, H), rv.BG)
    draw = ImageDraw.Draw(canvas)
    f_title, f_row, f_col, f_small = font(22, True), font(15, True), font(13, True), font(11, False)
    draw.text(
        (18, 12),
        "阶段 2B（解冻解码器 3,000 轮微调）视觉对比：base_000250 & 父本 2A-v2/15k vs 阶段 2B 全候选",
        fill=rv.WHITE,
        font=f_title,
    )
    draw.text(
        (18, 43),
        "左=正面、右=侧面（均取巡航段左摆/右撑典型迈步帧）；重点核查：低速大臂内收与躯干前倾变化、高速双肘对称及 2.00 m/s 手-胸间距",
        fill=rv.MUTED,
        font=font(12, False),
    )

    for ci, (ctitle, _) in enumerate(speeds):
        cx = row_lbl_w + ci * (pair_w + pad)
        draw.rectangle((cx, top_h, cx + pair_w, top_h + col_hdr_h - 4), fill=rv.PANEL_BG)
        draw.text((cx + pair_w // 2, top_h + 15), ctitle, fill=rv.ACCENT, font=f_col, anchor="mm")

    try:
        for ri, (label, ckpt_p, clr) in enumerate(rows):
            ry = top_h + col_hdr_h + ri * (cell_h + pad)
            sess = ReferenceEvaluator(onnx.load(str(ckpt_p / "policy_velocity.onnx")))
            draw.rectangle((pad, ry, row_lbl_w - pad, ry + cell_h), fill=rv.PANEL_BG)
            draw.text((row_lbl_w // 2, ry + cell_h // 2), label, fill=clr, font=f_row, anchor="mm", align="center")

            for ci, (_, spd) in enumerate(speeds):
                cx = row_lbl_w + ci * (pair_w + pad)
                goals, phases = mod.make_cmd_schedule([spd, 0.0, 0.0], stand_s=1.0, ramp_s=1.5, cruise_s=5.0, stop_s=1.5)
                res = mod.run_sim(model, c, feet, sess, goals)
                n = len(res["velocity"])
                c_idx = np.flatnonzero(phases[:n] == "cruise")[40:-20]
                mid = c_idx[len(c_idx) // 3 : 2 * len(c_idx) // 3]
                kn_l = np.degrees(res["qpos"][mid + 1, lk_i])
                kn_r = np.degrees(res["qpos"][mid + 1, rk_i])
                k = int(mid[int(np.argmax(kn_l - kn_r))])

                q_full = res["qpos"][k + 1]
                vx_m = float(res["velocity"][c_idx, 0].mean())
                pz_m = float(res["qpos"][c_idx + 1, 2].mean())
                srl_m = float(np.degrees(res["qpos"][c_idx + 1, srl_i]).mean())
                srr_m = float(np.degrees(res["qpos"][c_idx + 1, srr_i]).mean())
                el_m = float(np.degrees(res["qpos"][c_idx + 1, el_i]).mean())
                er_m = float(np.degrees(res["qpos"][c_idx + 1, er_i]).mean())
                wrl_m = float(np.degrees(res["qpos"][c_idx + 1, wrl_i]).mean())
                wrr_m = float(np.degrees(res["qpos"][c_idx + 1, wrr_i]).mean())
                caption = f"vx {vx_m:.2f} | pz {pz_m:.3f} | 展 {srl_m:+.0f}/{srr_m:+.0f} | 肘 {el_m:+.0f}/{er_m:+.0f} | 腕R {wrl_m:+.0f}/{wrr_m:+.0f}"

                im_f = ImageOps.fit(
                    view.render(q_full, 180, distance=2.25, elevation=-4.0, z_look=0.80),
                    (cell_w, cell_h - 22),
                    Image.Resampling.LANCZOS,
                )
                im_s = ImageOps.fit(
                    view.render(q_full, 90, distance=2.25, elevation=-4.0, z_look=0.80),
                    (cell_w, cell_h - 22),
                    Image.Resampling.LANCZOS,
                )
                canvas.paste(im_f, (cx, ry))
                canvas.paste(im_s, (cx + cell_w + 2, ry))
                draw.rectangle((cx, ry + cell_h - 22, cx + pair_w, ry + cell_h), fill="#0e181d")
                draw.text((cx + 4, ry + cell_h - 18), caption, fill=rv.WHITE, font=f_small)
            print(f"[ROW DONE] {label.replace(chr(10), ' ')}", flush=True)
    finally:
        view.close()

    out_png = S2B / "evaluation/阶段2B姿态对比抽帧.png"
    canvas.save(out_png)
    print(f"[SAVED] {out_png} ({W}x{H})", flush=True)


if __name__ == "__main__":
    main()
