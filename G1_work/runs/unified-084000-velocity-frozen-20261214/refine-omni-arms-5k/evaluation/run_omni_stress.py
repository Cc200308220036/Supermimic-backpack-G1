"""并行评测 refine-omni-arms-5k 全部 5 个检查点（step-001000~step-005000）+ 父本 toe-in-5k/001000 侧移/倒走手臂对照：
1. 31 项全速域（含去内八有符号 hip_yaw/foot_yaw/k-f）/ 全向（含侧移/倒走手臂肩俯仰/肩外展/肘角审计）/ 摩擦 / 抗推压力测试
2. 14 关节上肢自然度审计
3. 全速域 200 Hz 物理自碰撞力统计（slow / long-030 / 1.25 / 2.00，手-体 + 脚-脚）
4. 闭环直线反馈复测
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

import mujoco
import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/palm-comparison")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/slow-walk-finetune")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/arm-swing-lift-1000-3000/evaluation")

import run_stress_and_contact as mod  # noqa: E402
from evaluate import StraightLineFeedback, measure, schedule  # noqa: E402
from prepare_slow_walk import FPS, Geometry, cfg, gait, heading  # noqa: E402

EXP_DIR = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-velocity-frozen-20261214/refine-omni-arms-5k")
EVAL_DIR = EXP_DIR / "evaluation"
CKPT_DIR = next(EXP_DIR.glob("logs/SuperMimic-GenCoord-G1/*/checkpoints"))
PARENT_CKPT = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-velocity-frozen-20261214/refine-toe-in-5k/logs/SuperMimic-GenCoord-G1/2026-12-15_09-56-19/checkpoints/step-001000")
ROUTES = json.loads((EVAL_DIR / "routes.json").read_text())

ARM_JOINTS = [
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw",
    "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw",
]


def eval_one(item):
    label, ckpt_path, omni_only = item
    t0 = time.time()
    model, c, feet = gait.scene()
    names = c.layout["joint_names"]
    geo = Geometry(names)
    mapping = np.r_[np.arange(7), c.qpos]
    session = ReferenceEvaluator(onnx.load(str(Path(ckpt_path) / "policy_velocity.onnx")))

    def jidx(nm):
        return 7 + names.index(nm)

    l_kn, r_kn = jidx("left_knee_joint"), jidx("right_knee_joint")
    l_hy, r_hy = jidx("left_hip_yaw_joint"), jidx("right_hip_yaw_joint")
    l_hr, r_hr = jidx("left_hip_roll_joint"), jidx("right_hip_roll_joint")
    l_shp, r_shp = jidx("left_shoulder_pitch_joint"), jidx("right_shoulder_pitch_joint")
    l_shr, r_shr = jidx("left_shoulder_roll_joint"), jidx("right_shoulder_roll_joint")
    l_elb, r_elb = jidx("left_elbow_joint"), jidx("right_elbow_joint")
    l_arm_idx = [jidx(f"left_{j}_joint") for j in ARM_JOINTS]
    r_arm_idx = [jidx(f"right_{j}_joint") for j in ARM_JOINTS]
    torso_b = geo.model.body("torso_link").id
    lh_b, rh_b = geo.model.body("left_wrist_yaw_link").id, geo.model.body("right_wrist_yaw_link").id

    with np.load(cfg["inputs"]["standing_pose"]) as st:
        d0 = gait.load_start(model, c, st, 0, False)
        q0_z = float(d0.qpos[2])

    out = dict(
        checkpoint=label,
        speed_grid={},
        arm_14j={},
        combined_nav={},
        omni_arms={},
        friction={},
        pushes={},
        contacts_200hz={},
        line_feedback_on={},
    )

    if not omni_only:
        for spd in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.25, 2.00):
            goals, phases = mod.make_cmd_schedule([spd, 0.0, 0.0], stand_s=1.0, ramp_s=1.5, cruise_s=5.0, stop_s=2.5)
            res = mod.run_sim(model, c, feet, session, goals, track_contacts=(spd >= 1.2))
            if spd >= 1.2:
                out["contacts_200hz"][f"{spd:.2f}"] = res["contacts_200hz"]
            n = len(res["velocity"])
            ph = phases[:n]
            vx = res["velocity"][:, 0]
            avg_vx = uniform_filter1d(vx, FPS // 2, mode="nearest") if n >= 2 else vx
            d0_yaw = heading(res["qpos"][0, 3:7])
            side_vec = np.array([-np.sin(d0_yaw), np.cos(d0_yaw)])
            lat_max = float(np.abs((res["qpos"][:, :2] - res["qpos"][0, :2]) @ side_vec).max())
            c_idx = np.flatnonzero(ph == "cruise")
            if len(c_idx) > FPS:
                c_idx = c_idx[FPS // 2 :]
            row = dict(
                ok=not res["fell"],
                settled=mod.is_settled(res),
                vx_mean=round(float(vx[c_idx].mean()), 3) if len(c_idx) else None,
                vx_mae=round(float(np.abs(avg_vx[c_idx] - spd).mean()), 3) if len(c_idx) else None,
                lat_max=round(lat_max, 3),
            )
            if len(c_idx) >= 10:
                poses = res["qpos"][1:, mapping]
                sup = res["force"][:n] > 10.0
                pz = poses[c_idx, 2]
                st_kn = []
                for s_i, ki in enumerate((l_kn, r_kn)):
                    m_st = sup[c_idx, s_i]
                    if m_st.any():
                        st_kn.append(np.degrees(poses[c_idx[m_st], ki]))
                row.update(
                    pelvis_z=round(float(pz.mean()), 3),
                    pelvis_z_min=round(float(pz.min()), 3),
                    dz_stand_cm=round(float((pz.mean() - q0_z) * 100.0), 1),
                    st_kn=round(float(np.median(np.concatenate(st_kn))), 1) if st_kn else None,
                    kn_min=round(float(np.percentile(np.minimum(np.degrees(poses[c_idx, l_kn]), np.degrees(poses[c_idx, r_kn])), 10)), 1),
                    flight_pct=round(100.0 * float((sup[c_idx].sum(1) == 0).mean()), 1),
                    slip=round(float(res["slip"][c_idx].mean()), 3),
                    hip_yaw_lr=[round(float(np.degrees(poses[c_idx, l_hy]).mean()), 1),
                                round(float(np.degrees(poses[c_idx, r_hy]).mean()), 1)],
                    hip_roll_lr=[round(float(np.degrees(poses[c_idx, l_hr]).mean()), 1),
                                 round(float(np.degrees(poses[c_idx, r_hr]).mean()), 1)],
                )
                row.update(mod.analyze_speed_pose(geo, names, mapping, res, phases))
                m_geo, d_geo = geo.model, geo.data
                lf_b, rf_b = geo.feet
                pelv_b = m_geo.body("pelvis").id
                fdx = np.zeros(len(c_idx))
                lfy, rfy = [], []
                palm_l, palm_r, thumb_l, thumb_r = [], [], [], []
                do_arm14 = spd in (0.30, 0.50, 1.25, 2.00)
                for ki, ii in enumerate(c_idx):
                    geo.place(poses[ii])
                    R_p = d_geo.xmat[pelv_b].reshape(3, 3)
                    yaw_p = np.arctan2(R_p[1, 0], R_p[0, 0])
                    cy, sy = np.cos(yaw_p), np.sin(yaw_p)
                    Ry = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
                    lf_fwd = Ry.T @ d_geo.xmat[lf_b].reshape(3, 3)[:, 0]
                    rf_fwd = Ry.T @ d_geo.xmat[rf_b].reshape(3, 3)[:, 0]
                    lfy.append(np.degrees(np.arctan2(lf_fwd[1], lf_fwd[0])))
                    rfy.append(np.degrees(np.arctan2(rf_fwd[1], rf_fwd[0])))
                    hd = R_p[:2, 0]
                    hd = hd / max(np.linalg.norm(hd), 1e-8)
                    fdx[ki] = float((d_geo.xpos[lf_b, :2] - d_geo.xpos[rf_b, :2]) @ hd)
                    if do_arm14:
                        rt = d_geo.xmat[torso_b].reshape(3, 3)
                        rl = rt.T @ d_geo.xmat[lh_b].reshape(3, 3)
                        rr = rt.T @ d_geo.xmat[rh_b].reshape(3, 3)
                        palm_l.append(float(rl[1, 1])); palm_r.append(float(rr[1, 1]))
                        thumb_l.append(float(rl[0, 2])); thumb_r.append(float(rr[0, 2]))
                row["foot_yaw_lr"] = [round(float(np.mean(lfy)), 1), round(float(np.mean(rfy)), 1)]
                sh_diff = poses[c_idx, l_shp] - poses[c_idx, r_shp]
                row["sh_diff_anti_corr"] = (
                    round(float(np.corrcoef(sh_diff, fdx)[0, 1]), 2)
                    if (np.std(fdx) > 1e-5 and np.std(sh_diff) > 1e-5)
                    else None
                )
                if do_arm14:
                    a_info = dict(
                        palm_inward_lr=[round(float(np.mean(palm_l)), 2), round(float(np.mean(palm_r)), 2)],
                        thumb_fwd_lr=[round(float(np.mean(thumb_l)), 2), round(float(np.mean(thumb_r)), 2)],
                        joints={},
                    )
                    for k, jn in enumerate(ARM_JOINTS):
                        lv = np.degrees(poses[c_idx, l_arm_idx[k]])
                        rv = np.degrees(poses[c_idx, r_arm_idx[k]])
                        a_info["joints"][jn] = dict(
                            l_mean=round(float(lv.mean()), 1),
                            r_mean=round(float(rv.mean()), 1),
                            l_amp=round(float(np.percentile(lv, 95) - np.percentile(lv, 5)), 1),
                            r_amp=round(float(np.percentile(rv, 95) - np.percentile(rv, 5)), 1),
                        )
                    out["arm_14j"][f"{spd:.2f}"] = a_info
            out["speed_grid"][f"{spd:.2f}"] = row

    nav_cases = [
        ("rev_-0.30", (-0.30, 0.0, 0.0)),
        ("rev_-0.75", (-0.75, 0.0, 0.0)),
        ("side_+0.30", (0.0, 0.30, 0.0)),
        ("side_-0.30", (0.0, -0.30, 0.0)),
        ("side_+0.75", (0.0, 0.75, 0.0)),
        ("turn_+0.50", (0.0, 0.0, 0.50)),
        ("turn_-0.50", (0.0, 0.0, -0.50)),
        ("turn_+1.00", (0.0, 0.0, 1.00)),
        ("diag_+0.3_+0.3", (0.30, 0.30, 0.0)),
        ("diag_+0.3_-0.3", (0.30, -0.30, 0.0)),
        ("arc_0.5_+0.5", (0.50, 0.0, 0.50)),
        ("arc_0.5_-0.5", (0.50, 0.0, -0.50)),
    ]
    if omni_only:
        nav_cases = nav_cases[:5]
    for cname, cmd in nav_cases:
        goals, phases = mod.make_cmd_schedule(cmd, stand_s=1.0, ramp_s=1.5, cruise_s=4.0, stop_s=2.5)
        res = mod.run_sim(model, c, feet, session, goals)
        n = len(res["velocity"])
        c_idx = np.flatnonzero(phases[:n] == "cruise")
        if len(c_idx) > FPS:
            c_idx = c_idx[FPS // 2 :]
        if len(c_idx):
            active = [i for i, v in enumerate(cmd) if abs(v) > 1e-6]
            mae = float(np.mean([np.abs(uniform_filter1d(res["velocity"][:, i], FPS // 2, mode="nearest")[c_idx] - cmd[i]).mean() for i in active]))
            poses = res["qpos"][1:, mapping]
            if cname in ("rev_-0.30", "rev_-0.75", "side_+0.30", "side_-0.30", "side_+0.75"):
                lsp = np.degrees(poses[c_idx, l_shp]); rsp = np.degrees(poses[c_idx, r_shp])
                lsr = np.degrees(poses[c_idx, l_shr]); rsr = np.degrees(poses[c_idx, r_shr])
                lel = np.degrees(poses[c_idx, l_elb]); rel = np.degrees(poses[c_idx, r_elb])
                out["omni_arms"][cname] = dict(
                    sh_pitch_lr=[round(float(lsp.mean()), 1), round(float(rsp.mean()), 1)],
                    sh_pitch_p90_abs=[round(float(np.percentile(np.abs(lsp), 90)), 1),
                                      round(float(np.percentile(np.abs(rsp), 90)), 1)],
                    sh_roll_lr=[round(float(lsr.mean()), 1), round(float(rsr.mean()), 1)],
                    elbow_lr=[round(float(lel.mean()), 1), round(float(rel.mean()), 1)],
                    v_actual=[round(float(res["velocity"][c_idx, 0].mean()), 3),
                              round(float(res["velocity"][c_idx, 1].mean()), 3)],
                )
        else:
            mae = None
        out["combined_nav"][cname] = dict(ok=not res["fell"], settled=mod.is_settled(res), mae=round(mae, 3) if mae is not None else None)

    if omni_only:
        print(f"[DONE omni-ref] {label} in {time.time() - t0:.1f}s", flush=True)
        return label, out

    for mu in (0.45, 0.80, 1.20):
        goals, phases = mod.make_cmd_schedule([0.30, 0.0, 0.0], stand_s=1.0, ramp_s=1.5, cruise_s=5.0, stop_s=2.5)
        res = mod.run_sim(model, c, feet, session, goals, friction=mu)
        n = len(res["velocity"])
        c_idx = np.flatnonzero(phases[:n] == "cruise")
        if len(c_idx) > FPS:
            c_idx = c_idx[FPS // 2 :]
        vx = uniform_filter1d(res["velocity"][:, 0], FPS // 2, mode="nearest") if n >= 2 else res["velocity"][:, 0]
        mae = float(np.abs(vx[c_idx] - 0.30).mean()) if len(c_idx) else None
        out["friction"][f"mu_{mu:.2f}"] = dict(ok=not res["fell"], settled=mod.is_settled(res), mae=round(mae, 3) if mae is not None else None)

    for pname, dv in (
        ("lat_+0.35", (0.0, 0.35)), ("lat_-0.35", (0.0, -0.35)),
        ("fwd_+0.40", (0.40, 0.0)), ("bwd_-0.40", (-0.40, 0.0)),
        ("lat_+0.50", (0.0, 0.50)), ("lat_-0.50", (0.0, -0.50)),
    ):
        goals, phases = mod.make_cmd_schedule([0.30, 0.0, 0.0], stand_s=1.0, ramp_s=1.5, cruise_s=5.5, stop_s=2.5)
        res = mod.run_sim(model, c, feet, session, goals, push=(round(4.0 * FPS), dv))
        out["pushes"][pname] = dict(
            ok=not res["fell"],
            settled=mod.is_settled(res),
            max_tilt=round(float(res["tilt"].max()), 1) if len(res["tilt"]) else None,
        )

    for rname in ("slow", "long-030"):
        goals, _ = schedule(ROUTES[rname])
        res = mod.run_sim(model, c, feet, session, goals, track_contacts=True)
        out["contacts_200hz"][rname] = res["contacts_200hz"]

    for rname in ("slow", "long-030"):
        goals, phases = schedule(ROUTES[rname])
        with np.load(cfg["inputs"]["standing_pose"]) as stance:
            d_s = gait.load_start(model, c, stance, 0, False)
        mujoco.mj_forward(model, d_s)
        fb = StraightLineFeedback(d_s, 0.10)
        res = mod.run_sim(model, c, feet, session, goals, command_filter=fb)
        poses = res["qpos"][:, mapping]
        yaw = heading(poses[1:, 3:7]) - heading(poses[0, 3:7])
        vx, vy = res["velocity"][:, :2].T
        res["along_line_speed"] = vx * np.cos(yaw) - vy * np.sin(yaw)
        m = measure(geo, res, names, poses, goals, phases, min_speed=0.10, check_upper_body=True)
        out["line_feedback_on"][rname] = dict(
            completed=m["completed"],
            speed_mae=round(m["speed_mae_m_s"], 4) if m["speed_mae_m_s"] is not None else None,
            lat_max=round(m["lateral_max_abs_m"], 4),
            yaw_max=round(m["yaw_max_abs_deg"], 2),
            settled=m["settled_last_s"],
            hgap_min=round(min(m["hand_to_body_min_mm"]), 2),
        )

    print(f"[DONE] {label} in {time.time() - t0:.1f}s", flush=True)
    return label, out


def main():
    items = [(p.name, p, False) for p in sorted(CKPT_DIR.glob("step-*"))]
    items.append(("parent_toein_1k", PARENT_CKPT, True))
    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(items)) as ex:
        for lb, data in ex.map(eval_one, items):
            results[lb] = data
    out_path = EVAL_DIR / "压力测试与接触统计.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
