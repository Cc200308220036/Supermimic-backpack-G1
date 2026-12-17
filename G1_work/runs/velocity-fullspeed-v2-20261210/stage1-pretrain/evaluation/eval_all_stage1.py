"""并行评测 stage1-pretrain 全部 20 个检查点（step-005000~step-100000）+ 旧版 pretrain-100k 对照。"""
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

sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/arm-swing-lift-1000-3000/evaluation")
import run_stress_and_contact as mod  # noqa: E402

S1_ROOT = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-fullspeed-v2-20261210/stage1-pretrain")
CKPT_DIR = next(S1_ROOT.glob("logs/SuperMimic-GenCoord-G1/*/checkpoints"))
OLD_PRE = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/pretrain/logs/SuperMimic-GenCoord-G1/2026-12-06_14-30-05/checkpoints/step-100000")
OUT_JSON = S1_ROOT / "evaluation/stage1_all20_eval.json"


def eval_one(item):
    label, ckpt_path = item
    t0 = time.time()
    model, c, feet = mod.gait.scene()
    names = c.layout["joint_names"]
    geo = mod.Geometry(names)
    mapping = np.r_[np.arange(7), c.qpos]
    session = ReferenceEvaluator(onnx.load(str(Path(ckpt_path) / "policy_velocity.onnx")))

    def jidx(nm):
        return 7 + names.index(nm)

    l_kn, r_kn = jidx("left_knee_joint"), jidx("right_knee_joint")
    l_hp, r_hp = jidx("left_hip_pitch_joint"), jidx("right_hip_pitch_joint")

    with np.load(mod.cfg["inputs"]["standing_pose"]) as st:
        d0 = mod.gait.load_start(model, c, st, 0, False)
        q0_z = float(d0.qpos[2])

    out = dict(checkpoint=label, speeds={}, omni={})

    for spd in (0.15, 0.30, 0.50, 0.75, 1.25, 2.00):
        goals, phases = mod.make_cmd_schedule([spd, 0.0, 0.0], stand_s=0.8, ramp_s=1.5, cruise_s=4.0, stop_s=2.0)
        res = mod.run_sim(model, c, feet, session, goals)
        poses = res["qpos"][1:, mapping]
        n = len(poses)
        ph = phases[:n]
        c_idx = np.flatnonzero(ph == "cruise")
        if len(c_idx) > mod.FPS:
            c_idx = c_idx[mod.FPS // 2 :]

        d0_yaw = mod.heading(res["qpos"][0, 3:7])
        side_vec = np.array([-np.sin(d0_yaw), np.cos(d0_yaw)])
        lat_max = float(np.abs((res["qpos"][:, :2] - res["qpos"][0, :2]) @ side_vec).max())

        row = dict(
            ok=not res["fell"],
            settled=mod.is_settled(res),
            completed_s=round(n * mod.DT, 2),
            lat_max=round(lat_max, 3),
        )
        if len(c_idx) >= 10:
            vx = res["velocity"][:, 0]
            avg_vx = uniform_filter1d(vx, mod.FPS // 2, mode="nearest")
            sup = res["force"][:n] > 10.0
            pz = poses[c_idx, 2]
            st_kn, sw_kn, st_hp = [], [], []
            for s_i, (kn_i, hp_i) in enumerate(((l_kn, l_hp), (r_kn, r_hp))):
                m_st = sup[c_idx, s_i]
                m_sw = ~m_st
                if m_st.any():
                    st_kn.append(np.degrees(poses[c_idx[m_st], kn_i]))
                    st_hp.append(np.degrees(poses[c_idx[m_st], hp_i]))
                if m_sw.any():
                    sw_kn.append(np.degrees(poses[c_idx[m_sw], kn_i]))
            row.update(
                vx_mean=round(float(vx[c_idx].mean()), 3),
                vx_mae=round(float(np.abs(avg_vx[c_idx] - spd).mean()), 3),
                pelvis_z=round(float(pz.mean()), 3),
                pelvis_z_min=round(float(pz.min()), 3),
                dz_stand_cm=round(float((pz.mean() - q0_z) * 100.0), 1),
                st_kn=round(float(np.median(np.concatenate(st_kn))), 1) if st_kn else None,
                sw_kn95=round(float(np.percentile(np.concatenate(sw_kn), 95)), 1) if sw_kn else None,
                kn_min=round(float(np.percentile(np.minimum(np.degrees(poses[c_idx, l_kn]), np.degrees(poses[c_idx, r_kn])), 10)), 1),
                st_hp=round(float(np.median(np.concatenate(st_hp))), 1) if st_hp else None,
                flight_pct=round(100.0 * float((sup[c_idx].sum(1) == 0).mean()), 1),
                slip=round(float(res["slip"][c_idx].mean()), 3),
            )
            row.update(mod.analyze_speed_pose(geo, names, mapping, res, phases))
        out["speeds"][f"{spd:.2f}"] = row

    omni_cases = [
        ("rev_-0.30", (-0.30, 0.0, 0.0)),
        ("side_+0.30", (0.0, 0.30, 0.0)),
        ("side_-0.30", (0.0, -0.30, 0.0)),
        ("turn_+0.50", (0.0, 0.0, 0.50)),
        ("turn_-0.50", (0.0, 0.0, -0.50)),
    ]
    for cname, cmd in omni_cases:
        goals, phases = mod.make_cmd_schedule(cmd, stand_s=0.8, ramp_s=1.5, cruise_s=3.5, stop_s=2.0)
        res = mod.run_sim(model, c, feet, session, goals)
        n = len(res["velocity"])
        c_idx = np.flatnonzero(phases[:n] == "cruise")
        if len(c_idx) > mod.FPS:
            c_idx = c_idx[mod.FPS // 2 :]
        if len(c_idx) >= 10:
            active = [i for i, v in enumerate(cmd) if abs(v) > 1e-6]
            mae = float(np.mean([
                np.abs(uniform_filter1d(res["velocity"][:, i], mod.FPS // 2, mode="nearest")[c_idx] - cmd[i]).mean()
                for i in active
            ]))
        else:
            mae = None
        out["omni"][cname] = dict(
            ok=not res["fell"],
            settled=mod.is_settled(res),
            mae=round(mae, 3) if mae is not None else None,
        )

    print(f"[DONE] {label:16s} in {time.time() - t0:.1f}s", flush=True)
    return label, out


def main():
    items = [("old-pretrain-100k", OLD_PRE)] + [
        (p.name, p) for p in sorted(CKPT_DIR.glob("step-*"))
    ]
    n_workers = min(len(items), max(4, (os.cpu_count() or 8) // 2))
    print(f"Evaluating {len(items)} checkpoints with {n_workers} CPU workers...", flush=True)
    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for lb, data in ex.map(eval_one, items):
            results[lb] = data
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
