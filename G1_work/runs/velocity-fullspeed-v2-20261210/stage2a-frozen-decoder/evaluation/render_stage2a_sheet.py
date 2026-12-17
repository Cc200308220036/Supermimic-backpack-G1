"""渲染阶段 2A 姿态对比抽帧图：
6 行（base_000250 / arm_1500 / step-005000 / step-007500 / step-010000 / step-015000）
× 4 速档（0.30 / 0.50 / 1.25 / 2.00 m/s），每格左正面 + 右侧面，底部标注实测关键姿态指标。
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

S2A = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-fullspeed-v2-20261210/stage2a-frozen-decoder")
CKPT_DIR = next(S2A.glob("logs/SuperMimic-GenCoord-G1/*/checkpoints"))
ARM_DIR = next(
    Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/arm-swing-lift-1000-3000")
    .glob("logs/SuperMimic-GenCoord-G1/*/checkpoints")
)


def main():
    rows = [
        ("老高速标杆\nbase_000250", Path("/home/jeir/cyw/SuperMimic_ws/checkpoint_test/velocity-step-000250"), rv.AMBER),
        ("旧链路最佳姿态\narm_1500", ARM_DIR / "step-001500", rv.AMBER),
        ("阶段 2A 早期\nstep-005000", CKPT_DIR / "step-005000", rv.WHITE),
        ("阶段 2A 低MAE\nstep-007500", CKPT_DIR / "step-007500", rv.WHITE),
        ("阶段 2A 中后期\nstep-010000", CKPT_DIR / "step-010000", rv.WHITE),
        ("阶段 2A 首选\nstep-015000", CKPT_DIR / "step-015000", rv.ACCENT),
    ]
    speeds = [
        ("0.30 m/s 慢走（直腿/抬脚/摆臂）", 0.30),
        ("0.50 m/s 常规走（步幅/肘角）", 0.50),
        ("1.25 m/s 慢跑（直立度/膝角/摆臂）", 1.25),
        ("2.00 m/s 高速跑（防蹲跑/屈肘跑姿）", 2.00),
    ]

    model, c, feet = mod.gait.scene()
    names = c.layout["joint_names"]
    mapping = np.r_[np.arange(7), c.qpos]
    el_i = c.qpos[names.index("left_elbow_joint")]
    er_i = c.qpos[names.index("right_elbow_joint")]
    lk_i = c.qpos[names.index("left_knee_joint")]
    rk_i = c.qpos[names.index("right_knee_joint")]
    geo = mod.Geometry(names)
    view = rv.MultiView(model, width=480, height=450)

    cell_w, cell_h = 215, 265
    row_lbl_w, top_h, col_hdr_h, pad = 180, 74, 34, 8
    pair_w = cell_w * 2 + 2
    W = row_lbl_w + len(speeds) * (pair_w + pad) + pad
    H = top_h + col_hdr_h + len(rows) * (cell_h + pad) + pad

    canvas = Image.new("RGB", (W, H), rv.BG)
    draw = ImageDraw.Draw(canvas)
    f_title, f_row, f_col, f_small = font(24, True), font(17, True), font(15, True), font(12, False)
    draw.text(
        (18, 12),
        "阶段 2A（冻结共享解码器 15,000 轮）全速域姿态视觉对比：base_000250 & arm_1500 vs 2A 候选权重",
        fill=rv.WHITE,
        font=f_title,
    )
    draw.text(
        (18, 44),
        "每格左=正面视角、右=侧面视角（取巡航段典型迈步帧）；重点对比 0.30 腿型与抬脚、1.25/2.00 骨盆高度与双臂屈肘对称性",
        fill=rv.MUTED,
        font=f_small,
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
                poses = res["qpos"][1:, mapping]
                # Pick a clean mid-stride frame in the middle third of cruise where swing knee is lifted
                mid = c_idx[len(c_idx) // 3 : 2 * len(c_idx) // 3]
                sup = res["force"][:n] > 10.0
                # Prefer frame with clear single-support or peak knee difference (visible stride)
                kn_l = np.degrees(res["qpos"][mid + 1, lk_i])
                kn_r = np.degrees(res["qpos"][mid + 1, rk_i])
                # Pick left-swing / right-stance peak stride (kn_l - kn_r max) for consistent visual phase!
                score = kn_l - kn_r
                k = int(mid[int(np.argmax(score))])

                q_full = res["qpos"][k + 1]
                vx_m = float(res["velocity"][c_idx, 0].mean())
                pz_m = float(res["qpos"][c_idx + 1, 2].mean())
                st_kn_list = []
                for si, ki in enumerate((lk_i, rk_i)):
                    m_st = sup[c_idx, si]
                    if m_st.any():
                        st_kn_list.append(np.degrees(res["qpos"][c_idx[m_st] + 1, ki]))
                st_kn = float(np.median(np.concatenate(st_kn_list))) if st_kn_list else 0.0
                el_m = float(np.degrees(res["qpos"][c_idx + 1, el_i]).mean())
                er_m = float(np.degrees(res["qpos"][c_idx + 1, er_i]).mean())
                caption = f"vx {vx_m:.2f} | pz {pz_m:.3f}m | 膝 {st_kn:.0f}° | 肘 {el_m:+.0f}/{er_m:+.0f}°"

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
                draw.text((cx + 6, ry + cell_h - 19), caption, fill=rv.WHITE, font=f_small)
            print(f"[ROW DONE] {label.replace(chr(10), ' ')}", flush=True)
    finally:
        view.close()

    out_png = S2A / "evaluation/阶段2A姿态对比抽帧.png"
    canvas.save(out_png)
    print(f"[SAVED] {out_png} ({W}x{H})", flush=True)


if __name__ == "__main__":
    main()
