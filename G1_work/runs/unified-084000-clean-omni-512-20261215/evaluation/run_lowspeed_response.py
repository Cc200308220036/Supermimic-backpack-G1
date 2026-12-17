"""低速侧移（±0.15 / ±0.20 / ±0.25 / ±0.30 / ±0.35 m/s）与倒走（-0.15 / -0.20 / -0.30 m/s）
起步响应曲线专项评测：对比本轮全部 10 个检查点 vs 上一代真机权重 refine-omni-arms-5k/step-005000。
"""
import concurrent.futures
import json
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
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/palm-comparison")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/slow-walk-finetune")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/arm-swing-lift-1000-3000/evaluation")

import run_stress_and_contact as mod  # noqa: E402
from prepare_slow_walk import DT, FPS, gait, heading  # noqa: E402

EXP_DIR = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-clean-omni-512-20261215")
EVAL_DIR = EXP_DIR / "evaluation"
CKPT_DIR = EXP_DIR / "logs/SuperMimic-GenCoord-G1/2026-12-15_15-23-49/checkpoints"
PREV_CHAMP = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-velocity-frozen-20261214/refine-omni-arms-5k/logs/SuperMimic-GenCoord-G1/2026-12-15_11-26-20/checkpoints/step-005000")

CASES = [
    ("side_+0.15", (0.0, 0.15, 0.0), 1, 0.15),
    ("side_+0.20", (0.0, 0.20, 0.0), 1, 0.20),
    ("side_+0.25", (0.0, 0.25, 0.0), 1, 0.25),
    ("side_+0.30", (0.0, 0.30, 0.0), 1, 0.30),
    ("side_+0.35", (0.0, 0.35, 0.0), 1, 0.35),
    ("side_-0.15", (0.0, -0.15, 0.0), 1, -0.15),
    ("side_-0.20", (0.0, -0.20, 0.0), 1, -0.20),
    ("side_-0.25", (0.0, -0.25, 0.0), 1, -0.25),
    ("side_-0.30", (0.0, -0.30, 0.0), 1, -0.30),
    ("side_-0.35", (0.0, -0.35, 0.0), 1, -0.35),
    ("rev_-0.15", (-0.15, 0.0, 0.0), 0, -0.15),
    ("rev_-0.20", (-0.20, 0.0, 0.0), 0, -0.20),
    ("rev_-0.30", (-0.30, 0.0, 0.0), 0, -0.30),
]


def eval_one(item):
    label, ckpt_path = item
    t0 = time.time()
    model, c, feet = gait.scene()
    names = c.layout["joint_names"]
    mapping = np.r_[np.arange(7), c.qpos]
    session = ReferenceEvaluator(onnx.load(str(Path(ckpt_path) / "policy_velocity.onnx")))

    def jidx(nm):
        return 7 + names.index(nm)

    l_shp, r_shp = jidx("left_shoulder_pitch_joint"), jidx("right_shoulder_pitch_joint")
    l_shr, r_shr = jidx("left_shoulder_roll_joint"), jidx("right_shoulder_roll_joint")
    l_elb, r_elb = jidx("left_elbow_joint"), jidx("right_elbow_joint")

    out = {}
    for cname, cmd, axis, target in CASES:
        goals, phases = mod.make_cmd_schedule(cmd, stand_s=1.0, ramp_s=1.5, cruise_s=4.0, stop_s=2.5)
        res = mod.run_sim(model, c, feet, session, goals)
        n = len(res["velocity"])
        ph = phases[:n]
        c_idx = np.flatnonzero(ph == "cruise")
        if len(c_idx) > FPS:
            c_idx = c_idx[FPS // 2 :]

        v_axis = res["velocity"][:, axis]
        v_ortho = res["velocity"][:, 1 - axis]
        avg_v = uniform_filter1d(v_axis, FPS // 2, mode="nearest") if n >= 2 else v_axis

        # Startup latency: time from start of ramp_up until smoothed velocity reaches 50% of target
        ramp_idx = np.flatnonzero(ph == "ramp_up")
        t_ramp0 = int(ramp_idx[0]) if len(ramp_idx) else 0
        sgn = 1.0 if target > 0 else -1.0
        half_thr = 0.5 * abs(target)
        hit = np.flatnonzero((sgn * avg_v[t_ramp0:]) >= half_thr)
        t50_s = round(float(hit[0] * DT), 2) if len(hit) else None

        if len(c_idx):
            v_mean = float(v_axis[c_idx].mean())
            ratio_pct = round(100.0 * v_mean / target, 1)
            mae = float(np.abs(avg_v[c_idx] - target).mean())
            ortho_mean = float(v_ortho[c_idx].mean())
            poses = res["qpos"][1:, mapping]
            yaw = np.degrees(np.unwrap(heading(res["qpos"][:, 3:7]))) - np.degrees(heading(res["qpos"][0, 3:7]))
            yaw_max = float(np.abs(yaw[c_idx]).max())
            lsp = np.degrees(poses[c_idx, l_shp]); rsp = np.degrees(poses[c_idx, r_shp])
            lsr = np.degrees(poses[c_idx, l_shr]); rsr = np.degrees(poses[c_idx, r_shr])
            lel = np.degrees(poses[c_idx, l_elb]); rel = np.degrees(poses[c_idx, r_elb])
            out[cname] = dict(
                ok=not res["fell"],
                settled=mod.is_settled(res),
                target=target,
                v_actual=round(v_mean, 3),
                ratio_pct=ratio_pct,
                mae=round(mae, 3),
                ortho_v=round(ortho_mean, 3),
                t50_s=t50_s,
                yaw_max_deg=round(yaw_max, 1),
                sh_pitch_lr=[round(float(lsp.mean()), 1), round(float(rsp.mean()), 1)],
                sh_pitch_p90_abs=[round(float(np.percentile(np.abs(lsp), 90)), 1),
                                  round(float(np.percentile(np.abs(rsp), 90)), 1)],
                sh_roll_lr=[round(float(lsr.mean()), 1), round(float(rsr.mean()), 1)],
                elbow_lr=[round(float(lel.mean()), 1), round(float(rel.mean()), 1)],
            )
        else:
            out[cname] = dict(ok=not res["fell"], settled=False, target=target, v_actual=None, ratio_pct=None, mae=None)

    print(f"[DONE lowspeed] {label} in {time.time() - t0:.1f}s", flush=True)
    return label, out


def main():
    items = [(p.name, p) for p in sorted(CKPT_DIR.glob("step-*"))]
    items.append(("prev_omni_arms_5k", PREV_CHAMP))
    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(items)) as ex:
        for lb, data in ex.map(eval_one, items):
            results[lb] = data
    out_path = EVAL_DIR / "低速侧移倒走起步曲线.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
