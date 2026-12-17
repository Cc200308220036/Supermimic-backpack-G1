"""渲染一阶段候选权重（old-100k vs 75k/80k/90k/100k）的 shared_decoder 动作追踪 + 速度接口抽帧对比图，
并在留出集（未见过的新动作）上做一次泛化追踪对比。"""
import json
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

sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/official-upstream/supermimic/src")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/official-upstream/mjlab_research/src")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/palm-comparison")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/slow-walk-finetune")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/arm-swing-lift-1000-3000/evaluation")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-fullspeed-v2-20261210/stage1-pretrain/evaluation")

import eval_decoder_ceiling as edc  # noqa: E402
import prepare_slow_walk as psw  # noqa: E402
import render_videos as rv  # noqa: E402
import run_stress_and_contact as mod  # noqa: E402
from record import font  # noqa: E402

S1_ROOT = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-fullspeed-v2-20261210/stage1-pretrain")
CKPT_DIR = next(S1_ROOT.glob("logs/SuperMimic-GenCoord-G1/*/checkpoints"))
OLD_PRE = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/pretrain/logs/SuperMimic-GenCoord-G1/2026-12-06_14-30-05/checkpoints/step-100000")
HOLDOUT_PACKED = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/holdout-motion/packed")


def eval_holdout(ckpts):
    if not (HOLDOUT_PACKED / "motion_names.json").exists():
        print("No holdout-motion packed found, skipping holdout test.")
        return {}
    names = json.loads((HOLDOUT_PACKED / "motion_names.json").read_text())
    ends = np.load(HOLDOUT_PACKED / "motion_ends.npy")
    starts = np.r_[0, ends[:-1]]
    pos = np.load(HOLDOUT_PACKED / "root_pos_w.npy", mmap_mode="r")
    quat = np.load(HOLDOUT_PACKED / "root_quat_w.npy", mmap_mode="r")
    jpos = np.load(HOLDOUT_PACKED / "joint_pos.npy", mmap_mode="r")
    lin = np.load(HOLDOUT_PACKED / "root_lin_vel_w.npy", mmap_mode="r")
    ang = np.load(HOLDOUT_PACKED / "root_ang_vel_w.npy", mmap_mode="r")
    jvel = np.load(HOLDOUT_PACKED / "joint_vel.npy", mmap_mode="r")
    jnames = np.asarray(json.loads((HOLDOUT_PACKED / "joint_names.json").read_text()))

    # Pick 6 diverse holdout clips (even spacing across holdout)
    idxs = [i for i in range(len(names)) if (ends[i] - starts[i]) >= 120]
    pick = [idxs[int(k * len(idxs) / 6)] for k in range(6)]
    refs = []
    for idx in pick:
        lo = int(starts[idx])
        hi = min(int(ends[idx]), lo + 200)
        refs.append((names[idx], dict(
            fps=np.int32(50), joint_names=jnames,
            root_pos_w=np.array(pos[lo:hi], dtype=np.float32),
            root_quat_w=np.array(quat[lo:hi], dtype=np.float32),
            joint_pos=np.array(jpos[lo:hi], dtype=np.float32),
            root_lin_vel_w=np.array(lin[lo:hi], dtype=np.float32),
            root_ang_vel_w=np.array(ang[lo:hi], dtype=np.float32),
            joint_vel=np.array(jvel[lo:hi], dtype=np.float32),
        )))
    print(f"=== HOLDOUT UNSEEN MOTION TRACKING ({len(refs)} unseen clips) ===")
    out = {}
    for lb, p in ckpts:
        sim = psw.Simulation(p)
        ok_n, r_errs, j_errs = 0, [], []
        for nm, ref in refs:
            tr = sim.track(ref)
            poses = tr["poses"][::4]
            n = min(len(poses), len(ref["root_pos_w"]))
            ok_n += int(bool(tr["completed"]) and n == len(ref["root_pos_w"]))
            r_errs.append(float(np.linalg.norm(poses[:n, :3] - ref["root_pos_w"][:n], axis=-1).mean() * 100.0))
            j_errs.append(float(np.degrees(np.sqrt(np.mean((poses[:n, 7:] - ref["joint_pos"][:n]) ** 2)))))
        out[lb] = dict(ok=f"{ok_n}/{len(refs)}", root_cm=round(float(np.mean(r_errs)), 2), joint_deg=round(float(np.mean(j_errs)), 2))
        print(f"  {lb:17s} | ok={ok_n}/{len(refs)} | root_err={out[lb]['root_cm']:5.2f} cm | joint_rmse={out[lb]['joint_deg']:5.2f}°")
    return out


def main():
    rows = [
        ("old-pretrain-100k", OLD_PRE),
        ("step-075000", CKPT_DIR / "step-075000"),
        ("step-080000", CKPT_DIR / "step-080000"),
        ("step-090000", CKPT_DIR / "step-090000"),
        ("step-100000", CKPT_DIR / "step-100000"),
    ]
    ho = eval_holdout(rows)
    (S1_ROOT / "evaluation/stage1_holdout_tracking.json").write_text(json.dumps(ho, ensure_ascii=False, indent=2) + "\n")

    # Render 5-row x 4-col visual contact sheet
    refs = {tag: ref for tag, _, ref in edc.pick_test_clips()}
    model, c, feet = mod.gait.scene()
    names = c.layout["joint_names"]
    geo = mod.Geometry(names)
    mapping = np.r_[np.arange(7), c.qpos]
    view = rv.MultiView(model, width=480, height=450)

    cols = [
        ("解码器追踪: 清洗慢走 0.30", "track", "low_reha_0.30"),
        ("解码器追踪: 直立慢跑 1.66", "track", "high_jog_1.66"),
        ("解码器追踪: 高速冲刺 2.14", "track", "high_run_2.14"),
        ("一阶段速度接口: 2.00 m/s", "vel", 2.00),
    ]
    cell_w, cell_h = 215, 275
    row_lbl_w, top_h, col_hdr_h, pad = 185, 74, 34, 8
    pair_w = cell_w * 2 + 2
    W = row_lbl_w + len(cols) * (pair_w + pad) + pad
    H = top_h + col_hdr_h + len(rows) * (cell_h + pad) + pad

    canvas = Image.new("RGB", (W, H), rv.BG)
    draw = ImageDraw.Draw(canvas)
    f_title, f_row, f_col, f_small = font(24, True), font(17, True), font(16, True), font(13, False)
    draw.text((18, 12), "新第一阶段（10 万轮）候选权重对比抽帧：shared_decoder 动作追踪上限 + 2.00 m/s 速度接口", fill=rv.WHITE, font=f_title)
    draw.text((18, 44), "左=正面视角，右=侧面视角（重点核查：低速清洗宽步追踪、高速 1.66/2.14 m/s 直立骨盆高与自然跑姿屈肘）", fill=rv.MUTED, font=f_small)

    for ci, (ctitle, _, _) in enumerate(cols):
        cx = row_lbl_w + ci * (pair_w + pad)
        draw.rectangle((cx, top_h, cx + pair_w, top_h + col_hdr_h - 4), fill=rv.PANEL_BG)
        draw.text((cx + pair_w // 2, top_h + 15), ctitle, fill=rv.ACCENT, font=f_col, anchor="mm")

    try:
        for ri, (lb, ckpt_p) in enumerate(rows):
            ry = top_h + col_hdr_h + ri * (cell_h + pad)
            sim = psw.Simulation(ckpt_p)
            sess = ReferenceEvaluator(onnx.load(str(ckpt_p / "policy_velocity.onnx")))

            draw.rectangle((pad, ry, row_lbl_w - pad, ry + cell_h), fill=rv.PANEL_BG)
            clr = rv.AMBER if lb == "old-pretrain-100k" else (rv.ACCENT if lb == "step-090000" else rv.WHITE)
            title_lb = "旧一阶段基线\nold-pretrain-100k" if lb == "old-pretrain-100k" else f"新一阶段候选\n{lb}"
            if lb in ho:
                title_lb += f"\n留出误差 {ho[lb]['root_cm']:.1f}cm"
            draw.text((row_lbl_w // 2, ry + cell_h // 2), title_lb, fill=clr, font=f_row, anchor="mm", align="center")

            for ci, (_, mode, arg) in enumerate(cols):
                cx = row_lbl_w + ci * (pair_w + pad)
                if mode == "track":
                    ref = refs[arg]
                    tr = sim.track(ref)
                    poses = tr["poses"][::4]
                    k = min(len(poses) - 1, max(40, len(poses) // 2))
                    # Convert pose order (7 + controller.qpos) back to full mujoco qpos
                    q_full = np.zeros(model.nq)
                    q_full[:7] = poses[k, :7]
                    q_full[c.qpos] = poses[k, 7:]
                    pz = float(poses[k, 2])
                    r_err = float(np.linalg.norm(poses[: len(ref["root_pos_w"]), :3] - ref["root_pos_w"][: len(poses)], axis=-1).mean() * 100.0)
                    el_i, er_i = 7 + names.index("left_elbow_joint"), 7 + names.index("right_elbow_joint")
                    el, er = np.degrees(poses[k, el_i]), np.degrees(poses[k, er_i])
                    caption = f"pz {pz:.3f}m | 误差 {r_err:4.1f}cm | 肘 {el:+.0f}/{er:+.0f}°"
                else:
                    goals, phases = mod.make_cmd_schedule([arg, 0.0, 0.0], stand_s=0.8, ramp_s=1.5, cruise_s=4.0, stop_s=1.0)
                    res = mod.run_sim(model, c, feet, sess, goals)
                    idxs = np.flatnonzero(phases[: len(res["velocity"])] == "cruise")[30:]
                    k = int(idxs[len(idxs) // 2])
                    q_full = res["qpos"][k + 1]
                    pz = float(q_full[2])
                    vx_m = float(res["velocity"][idxs, 0].mean())
                    el_i, er_i = c.qpos[names.index("left_elbow_joint")], c.qpos[names.index("right_elbow_joint")]
                    el, er = np.degrees(q_full[el_i]), np.degrees(q_full[er_i])
                    caption = f"vx {vx_m:.2f} | pz {pz:.3f}m | 肘 {el:+.0f}/{er:+.0f}°"

                im_f = ImageOps.fit(view.render(q_full, 180, distance=2.25, elevation=-4.0, z_look=0.80), (cell_w, cell_h - 24), Image.Resampling.LANCZOS)
                im_s = ImageOps.fit(view.render(q_full, 90, distance=2.25, elevation=-4.0, z_look=0.80), (cell_w, cell_h - 24), Image.Resampling.LANCZOS)
                canvas.paste(im_f, (cx, ry))
                canvas.paste(im_s, (cx + cell_w + 2, ry))
                draw.rectangle((cx, ry + cell_h - 24, cx + pair_w, ry + cell_h), fill="#0e181d")
                draw.text((cx + 8, ry + cell_h - 21), caption, fill=rv.WHITE, font=f_small)
    finally:
        view.close()

    out_png = S1_ROOT / "evaluation/一阶段候选权重姿态对比抽帧.png"
    canvas.save(out_png)
    print(f"[PNG] Saved -> {out_png} ({W}x{H})")


if __name__ == "__main__":
    main()
