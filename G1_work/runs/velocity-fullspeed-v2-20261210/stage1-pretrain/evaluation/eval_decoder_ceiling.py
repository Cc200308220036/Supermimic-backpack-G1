"""对一阶段后段候选权重（65k~100k + 旧一阶段 100k）直接评测 MotionEncoder + shared_decoder 动作追踪上限
（覆盖清洗后的低速宽步 CMU/Rehazenter 与筛选后的中高速直立走/跑片段），并补测 200Hz 物理自碰撞。"""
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

sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/official-upstream/supermimic/src")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/official-upstream/mjlab_research/src")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/palm-comparison")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/slow-walk-finetune")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/arm-swing-lift-1000-3000/evaluation")

import prepare_slow_walk as psw  # noqa: E402
import run_stress_and_contact as mod  # noqa: E402

S1_ROOT = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-fullspeed-v2-20261210/stage1-pretrain")
CKPT_DIR = next(S1_ROOT.glob("logs/SuperMimic-GenCoord-G1/*/checkpoints"))
OLD_PRE = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/pretrain/logs/SuperMimic-GenCoord-G1/2026-12-06_14-30-05/checkpoints/step-100000")
PACKED = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-fullspeed-v2-20261210/data/motions/packed")
SEL = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-fullspeed-v2-20261210/data/motions/selection.json")
OUT_JSON = S1_ROOT / "evaluation/stage1_decoder_ceiling.json"


def pick_test_clips():
    names = json.loads((PACKED / "motion_names.json").read_text())
    ends = np.load(PACKED / "motion_ends.npy")
    starts = np.r_[0, ends[:-1]]
    sel = json.loads(SEL.read_text())["clips"]
    name_to_idx = {n: i for i, n in enumerate(names)}

    chosen = []
    # 1. CMU 0.10 & 0.15
    for prefix, tag in (("cmu_120_19_walk_10@", "low_cmu_0.10"), ("cmu_120_19_walk_15@", "low_cmu_0.15")):
        idx = next(i for i, n in enumerate(names) if n.startswith(prefix))
        chosen.append((tag, idx, 0, min(200, int(ends[idx] - starts[idx]))))

    # 2. Rehazenter ~0.30 & ~0.50 (pick closest forward_m_s from selection.json)
    reha = [c for c in sel if c["data_source"] == "Rehazenter C1" and c["phase"] == "持续前行"]
    for target_v, tag in ((0.30, "low_reha_0.30"), (0.50, "low_reha_0.50")):
        best = min(reha, key=lambda c: abs(c["forward_m_s"] - target_v))
        src = best["source_id"]
        idx = next(i for i, n in enumerate(names) if n.rsplit("@", 1)[0] == src)
        chosen.append((tag, idx, 0, min(200, int(ends[idx] - starts[idx]))))

    # 3. Curated mid/high-speed clips: 0.83, 1.23, 1.66, 2.14 m/s
    curated = [c for c in sel if c["data_source"] == "BONES-SEED-CURATED" and not c.get("mirrored")]
    for target_v, tag in ((0.83, "mid_walk_0.83"), (1.23, "high_jog_1.23"), (1.66, "high_jog_1.66"), (2.14, "high_run_2.14")):
        best = min(curated, key=lambda c: abs(c["forward_m_s"] - target_v))
        idx = int(best["index"])
        chosen.append((tag, idx, 0, min(200, int(ends[idx] - starts[idx]))))

    pos = np.load(PACKED / "root_pos_w.npy", mmap_mode="r")
    quat = np.load(PACKED / "root_quat_w.npy", mmap_mode="r")
    jpos = np.load(PACKED / "joint_pos.npy", mmap_mode="r")
    lin = np.load(PACKED / "root_lin_vel_w.npy", mmap_mode="r")
    ang = np.load(PACKED / "root_ang_vel_w.npy", mmap_mode="r")
    jvel = np.load(PACKED / "joint_vel.npy", mmap_mode="r")
    jnames = np.asarray(json.loads((PACKED / "joint_names.json").read_text()))

    refs = []
    for tag, idx, s0, s1 in chosen:
        lo, hi = int(starts[idx]) + s0, int(starts[idx]) + s1
        refs.append((
            tag,
            names[idx],
            dict(
                fps=np.int32(50),
                joint_names=jnames,
                root_pos_w=np.array(pos[lo:hi], dtype=np.float32),
                root_quat_w=np.array(quat[lo:hi], dtype=np.float32),
                joint_pos=np.array(jpos[lo:hi], dtype=np.float32),
                root_lin_vel_w=np.array(lin[lo:hi], dtype=np.float32),
                root_ang_vel_w=np.array(ang[lo:hi], dtype=np.float32),
                joint_vel=np.array(jvel[lo:hi], dtype=np.float32),
            ),
        ))
    return refs


def eval_one(item):
    label, ckpt_path = item
    t0 = time.time()
    refs = pick_test_clips()
    sim = psw.Simulation(Path(ckpt_path))
    geo = mod.Geometry(sim.names)
    m_geo, d_geo = geo.model, geo.data
    def jidx(nm): return 7 + sim.names.index(nm)
    l_kn, r_kn = jidx("left_knee_joint"), jidx("right_knee_joint")
    l_hy, r_hy = jidx("left_hip_yaw_joint"), jidx("right_hip_yaw_joint")
    l_elb, r_elb = jidx("left_elbow_joint"), jidx("right_elbow_joint")
    lf_b, rf_b = geo.feet
    pelvis_b = m_geo.body("pelvis").id
    torso_b = geo.torso

    track_res = {}
    for tag, clip_name, ref in refs:
        tr = sim.track(ref)
        # actual is recorded at 4 substeps per control tick -> take every 4th frame matching ref
        poses = tr["poses"][::4]
        n = min(len(poses), len(ref["root_pos_w"]))
        p_act = poses[:n]
        ok = bool(tr["completed"]) and n == len(ref["root_pos_w"])
        root_err_cm = float(np.linalg.norm(p_act[:, :3] - ref["root_pos_w"][:n], axis=-1).mean() * 100.0)
        j_rmse_deg = float(np.degrees(np.sqrt(np.mean((p_act[:, 7:] - ref["joint_pos"][:n]) ** 2))))

        # Measure tracked geometry on steady frames [10..n]
        sl = slice(min(10, n - 1), n)
        p_s = p_act[sl]
        sup = tr["force"][: n - 1] > 10.0
        pz_mean = float(p_s[:, 2].mean())
        dys, tps, soles = [], [], []
        for p in p_s:
            geo.place(p)
            R_p = d_geo.xmat[pelvis_b].reshape(3, 3)
            R_t = d_geo.xmat[torso_b].reshape(3, 3)
            hd = R_p[:2, 0]
            hd = hd / max(np.linalg.norm(hd), 1e-8)
            side_v = np.array([-hd[1], hd[0]])
            dys.append(float((d_geo.xpos[lf_b, :2] - d_geo.xpos[rf_b, :2]) @ side_v) * 100.0)
            tps.append(float(np.degrees(np.arctan2(R_t[:2, 2] @ hd, R_t[2, 2]))))
            sz = [
                min(d_geo.geom_xpos[g, 2] - m_geo.geom_size[g, 0] - m_geo.geom_size[g, 1] * abs(d_geo.geom_xmat[g, 8]) for g in grp)
                for grp in geo.soles
            ]
            soles.append(max(sz) * 1000.0)

        hy_p50 = float(np.median(np.maximum(np.abs(np.degrees(p_s[:, l_hy])), np.abs(np.degrees(p_s[:, r_hy])))))
        elb_p50 = float(np.median(0.5 * (np.degrees(p_s[:, l_elb]) + np.degrees(p_s[:, r_elb]))))
        # Stance knee
        st_kns = []
        for si, ki in enumerate((l_kn, r_kn)):
            m_st = sup[min(10, len(sup) - 1) :, si]
            if m_st.any():
                st_kns.append(np.degrees(p_act[min(10, len(sup) - 1) + 1 : min(10, len(sup) - 1) + 1 + len(m_st), ki][m_st]))
        st_kn = float(np.median(np.concatenate(st_kns))) if st_kns else None

        track_res[tag] = dict(
            clip=clip_name,
            ok=ok,
            root_err_cm=round(root_err_cm, 2),
            joint_rmse_deg=round(j_rmse_deg, 2),
            pelvis_z=round(pz_mean, 3),
            f_dy=round(float(np.median(dys)), 1),
            hy_p50=round(hy_p50, 1),
            tp=round(float(np.median(tps)), 1),
            sw95=round(float(np.percentile(soles, 95)), 1),
            st_kn=round(st_kn, 1) if st_kn is not None else None,
            elb=round(elb_p50, 1),
        )

    # 200Hz contact on policy_velocity.onnx at 0.30 and 1.25 m/s
    sess = ReferenceEvaluator(onnx.load(str(Path(ckpt_path) / "policy_velocity.onnx")))
    contacts = {}
    for spd in (0.30, 1.25):
        goals, _ = mod.make_cmd_schedule([spd, 0.0, 0.0], stand_s=0.8, ramp_s=1.5, cruise_s=4.0, stop_s=2.0)
        res = mod.run_sim(sim.model, sim.controller, sim.feet, sess, goals, track_contacts=True)
        contacts[f"{spd:.2f}"] = res["contacts_200hz"]

    print(f"[DONE] {label:17s} in {time.time() - t0:.1f}s", flush=True)
    return label, dict(checkpoint=label, motion_tracking=track_res, contacts_200hz=contacts)


def main():
    items = [("old-pretrain-100k", OLD_PRE)] + [
        (f"step-{s:06d}", CKPT_DIR / f"step-{s:06d}")
        for s in (65000, 70000, 75000, 80000, 85000, 90000, 95000, 100000)
    ]
    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(items)) as ex:
        for lb, data in ex.map(eval_one, items):
            results[lb] = data
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
