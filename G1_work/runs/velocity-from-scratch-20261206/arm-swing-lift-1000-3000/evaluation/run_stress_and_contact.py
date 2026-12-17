"""并行评测 arm-swing-lift-1000-3000 全部 6 检查点（+ parent-1k 基线对照）：
1. 31 项全速域/全向/摩擦/抗推压力测试（含各速档摆臂与抬脚指标）
2. 200 Hz 物理自碰撞力统计（手-躯干/髋腿 + 脚-脚）
3. 闭环直线反馈（line_feedback=True）复测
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

ROOT = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206")
RUN = ROOT / "arm-swing-lift-1000-3000"
EVAL_DIR = RUN / "evaluation"
CKPT_DIR = RUN / "logs/SuperMimic-GenCoord-G1/2026-12-10_09-57-32/checkpoints"
PARENT_CKPT = ROOT / "leg-alignment-25000-5000/logs/SuperMimic-GenCoord-G1/2026-12-08_21-10-42/checkpoints/step-001000"

sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/palm-comparison")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/slow-walk-finetune")

from evaluate import StraightLineFeedback, measure, schedule  # noqa: E402
from prepare_slow_walk import DT, FPS, Geometry, cfg, correlation, gait, heading  # noqa: E402

ROUTES = json.loads((EVAL_DIR / "routes.json").read_text())


def make_cmd_schedule(target_cmd, stand_s=1.0, ramp_s=1.5, cruise_s=5.0, stop_s=2.5):
    target = np.asarray(target_cmd, dtype=np.float32)
    zero = np.zeros(3, dtype=np.float32)
    segs = [
        (stand_s, zero, zero, "stand"),
        (ramp_s, zero, target, "ramp_up"),
        (cruise_s, target, target, "cruise"),
        (ramp_s, target, zero, "ramp_dn"),
        (stop_s, zero, zero, "stop"),
    ]
    cmds, phases = [], []
    for dur, a, b, name in segs:
        n = round(dur * FPS)
        t = np.linspace(0.0, 1.0, n + 1)[1:, None]
        cmds.append(a[None, :] + (b - a)[None, :] * t)
        phases.extend([name] * n)
    return np.vstack(cmds).astype(np.float32), np.array(phases)


def run_sim(model, c, feet, session, goals, *, command_filter=None, push=None, track_contacts=False, friction=None):
    ground_id = model.geom("terrain").id
    orig_fric = model.geom_friction[ground_id].copy()
    if friction is not None:
        model.geom_friction[ground_id, 0] = float(friction)
    try:
        with np.load(cfg["inputs"]["standing_pose"]) as stance:
            d = gait.load_start(model, c, stance, 0, False)
        mujoco.mj_forward(model, d)
        history = np.tile(c.sensor(d, gait.rotation(d.qpos[3:7]), np.zeros(model.nu)), (10, 1))
        poses, twists, supports, slip, tilts = [d.qpos.copy()], [], [], [], []
        torso = model.body("robot/torso_link").id
        applied, fell = [], False

        hand_geoms = set()
        lfoot_geoms, rfoot_geoms = set(), set()
        for g in range(model.ngeom):
            nm = model.geom(g).name or ""
            if "hand_collision" in nm or "wrist_collision" in nm:
                hand_geoms.add(g)
            if "left_foot" in nm and "collision" in nm:
                lfoot_geoms.add(g)
            if "right_foot" in nm and "collision" in nm:
                rfoot_geoms.add(g)

        contact_peak = 0.0
        contact_substeps = 0
        total_substeps = 0
        cur_run = 0
        max_run = 0
        episodes = 0
        pair_counts = {}
        ff_peak = 0.0
        ff_substeps = 0
        f6 = np.zeros(6)

        push_tick, push_dv = push if push is not None else (-1, None)

        for tick, goal in enumerate(goals):
            if tick == push_tick:
                d.qvel[0] += push_dv[0]
                d.qvel[1] += push_dv[1]
            if command_filter is not None:
                goal = command_filter(d, goal)
                applied.append(goal)
            features = [x.ravel() for x in np.split(history, [3, 6, 35, 64], axis=1)]
            obs = np.concatenate([*features, goal]).astype(np.float32)[None]
            action = session.run(["actions"], {"obs": obs})[0][0]
            d.ctrl[c.ctrl] = c.offset + c.scale * action

            if track_contacts:
                for _ in range(4):
                    mujoco.mj_step(model, d)
                    total_substeps += 1
                    sub_hit = False
                    for ci in range(d.ncon):
                        con = d.contact[ci]
                        g1, g2 = int(con.geom1), int(con.geom2)
                        if g1 == ground_id or g2 == ground_id:
                            continue
                        is_hand = (g1 in hand_geoms) or (g2 in hand_geoms)
                        is_ff = (g1 in lfoot_geoms and g2 in rfoot_geoms) or (g2 in lfoot_geoms and g1 in rfoot_geoms)
                        if not (is_hand or is_ff):
                            continue
                        mujoco.mj_contactForce(model, d, ci, f6)
                        fn = float(np.linalg.norm(f6[:3]))
                        if fn < 0.01:
                            continue
                        if is_hand:
                            sub_hit = True
                            if fn > contact_peak:
                                contact_peak = fn
                            n1, n2 = model.geom(g1).name, model.geom(g2).name
                            key = " <-> ".join(sorted((n1, n2)))
                            pair_counts[key] = pair_counts.get(key, 0) + 1
                        if is_ff:
                            ff_substeps += 1
                            if fn > ff_peak:
                                ff_peak = fn
                    if sub_hit:
                        contact_substeps += 1
                        if cur_run == 0:
                            episodes += 1
                        cur_run += 1
                        if cur_run > max_run:
                            max_run = cur_run
                    else:
                        cur_run = 0
            else:
                mujoco.mj_step(model, d, nstep=4)

            mujoco.mj_forward(model, d)
            rot = gait.rotation(d.qpos[3:7])
            history[:-1] = history[1:]
            history[-1] = c.sensor(d, rot, action)
            hd = rot[:2, 0] / np.linalg.norm(rot[:2, 0])
            vx, vy = d.qvel[:2]
            twists.append([hd @ [vx, vy], hd @ [vy, -vx], (rot @ d.qvel[3:6])[2]])
            force, slide = gait.contacts(model, d, c, feet, ground_id)
            supports.append(force)
            slip.append(slide)
            tilt = np.degrees(np.arccos(np.clip(d.xmat[torso, 8], -1, 1)))
            tilts.append(tilt)
            poses.append(d.qpos.copy())
            if not np.isfinite(d.qpos).all() or d.qpos[2] < 0.48 or tilt > 45.0:
                fell = True
                break

        res = dict(
            qpos=np.array(poses),
            velocity=np.array(twists),
            force=np.array(supports),
            slip=np.array(slip),
            tilt=np.array(tilts),
            fell=fell,
        )
        if command_filter is not None:
            res["applied_commands"] = np.asarray(applied).reshape(-1, 3)
        if track_contacts:
            res["contacts_200hz"] = dict(
                peak_force_N=round(contact_peak, 2),
                contact_frame_pct=round(100.0 * contact_substeps / max(1, total_substeps), 2),
                max_continuous_s=round(max_run * 0.005, 3),
                contact_episodes=episodes,
                pairs=pair_counts,
                foot_foot_peak_N=round(ff_peak, 2),
                foot_foot_frames=ff_substeps,
            )
        return res
    finally:
        model.geom_friction[ground_id] = orig_fric


def is_settled(res):
    if res["fell"] or len(res["velocity"]) < FPS:
        return False
    v = res["velocity"][-FPS:]
    sup = res["force"][-FPS:] > 10.0
    return bool(
        (np.linalg.norm(v[:, :2], axis=-1) < 0.05).all()
        and (np.abs(v[:, 2]) < 0.10).all()
        and sup.all()
    )


def analyze_speed_pose(geo, names, mapping, res, phases):
    poses = res["qpos"][1:, mapping]
    m_geo, d_geo = geo.model, geo.data
    n = len(poses)
    cruise = (phases[:n] == "cruise")
    # Skip first 0.5 s of cruise to measure steady state
    c_idx = np.flatnonzero(cruise)
    if len(c_idx) > FPS:
        c_idx = c_idx[FPS // 2 :]
    if len(c_idx) < 10:
        return {}
    sup = res["force"][:n] > 10.0

    # Joint indices in poses[:, 7:]
    def jidx(nm):
        return 7 + names.index(nm)

    l_hy, r_hy = jidx("left_hip_yaw_joint"), jidx("right_hip_yaw_joint")
    l_kn, r_kn = jidx("left_knee_joint"), jidx("right_knee_joint")
    l_shp, r_shp = jidx("left_shoulder_pitch_joint"), jidx("right_shoulder_pitch_joint")
    l_shy, r_shy = jidx("left_shoulder_yaw_joint"), jidx("right_shoulder_yaw_joint")
    l_elb, r_elb = jidx("left_elbow_joint"), jidx("right_elbow_joint")

    l_knee_b = m_geo.body("left_knee_link").id
    r_knee_b = m_geo.body("right_knee_link").id
    l_foot_b, r_foot_b = geo.feet
    torso_b = geo.torso
    pelvis_b = m_geo.body("pelvis").id

    f_dy_list, k_dy_list, tp_list, h_lr_list = [], [], [], []
    feet_pos = np.zeros((len(c_idx), 2, 3))
    hands_x = np.zeros((len(c_idx), 2))
    sole_z = np.zeros((len(c_idx), 2))
    for k, i in enumerate(c_idx):
        geo.place(poses[i])
        R_p = d_geo.xmat[pelvis_b].reshape(3, 3)
        R_t = d_geo.xmat[torso_b].reshape(3, 3)
        # Forward pitch of torso (deg, positive = lean forward)
        tp_list.append(np.degrees(np.arctan2(R_t[0, 2], R_t[2, 2]) if False else np.arcsin(np.clip(-R_t[2, 0], -1, 1))))
        # Recompute exact torso forward pitch in heading frame
        hd = R_p[:2, 0]
        hd = hd / max(np.linalg.norm(hd), 1e-8)
        tp_list[-1] = float(np.degrees(np.arctan2(R_t[:2, 2] @ hd, R_t[2, 2])))
        # Lateral distance in pelvis heading frame
        side_v = np.array([-hd[1], hd[0]])
        lf, rf = d_geo.xpos[l_foot_b], d_geo.xpos[r_foot_b]
        lk, rk = d_geo.xpos[l_knee_b], d_geo.xpos[r_knee_b]
        f_dy_list.append(float((lf[:2] - rf[:2]) @ side_v) * 100.0)
        k_dy_list.append(float((lk[:2] - rk[:2]) @ side_v) * 100.0)
        feet_pos[k, 0] = lf
        feet_pos[k, 1] = rf
        hx = ((d_geo.geom_xpos[geo.hands] - d_geo.xpos[torso_b]) @ R_t)[:, 0]
        hands_x[k] = hx
        h_lr_list.append(float((hx[0] - hx[1]) * 100.0))
        for s_i, group in enumerate(geo.soles):
            sole_z[k, s_i] = min(
                d_geo.geom_xpos[g, 2] - m_geo.geom_size[g, 0] - m_geo.geom_size[g, 1] * abs(d_geo.geom_xmat[g, 8])
                for g in group
            )

    sw_vals = []
    kn_vals = []
    for s_i, kn_i in enumerate((l_kn, r_kn)):
        mask = ~sup[c_idx, s_i]
        if mask.any():
            sw_vals.append(sole_z[mask, s_i] * 1000.0)
            kn_vals.append(np.degrees(poses[c_idx[mask], kn_i]))
    sw95 = float(np.percentile(np.concatenate(sw_vals), 95)) if sw_vals else 0.0
    kn95 = float(np.percentile(np.concatenate(kn_vals), 95)) if kn_vals else 0.0

    hy_l = np.degrees(poses[c_idx, l_hy])
    hy_r = np.degrees(poses[c_idx, r_hy])
    hy_max_p50 = float(np.median(np.maximum(np.abs(hy_l), np.abs(hy_r))))

    shy_l = np.degrees(poses[c_idx, l_shy])
    shy_r = np.degrees(poses[c_idx, r_shy])
    shy_max_p50 = float(np.median(np.maximum(np.abs(shy_l), np.abs(shy_r))))

    shp_l = np.degrees(poses[c_idx, l_shp])
    shp_r = np.degrees(poses[c_idx, r_shp])
    shp_amp = [
        round(float(np.percentile(shp_l, 95) - np.percentile(shp_l, 5)), 1),
        round(float(np.percentile(shp_r, 95) - np.percentile(shp_r, 5)), 1),
    ]
    elb = [
        round(float(np.median(np.degrees(poses[c_idx, l_elb]))), 1),
        round(float(np.median(np.degrees(poses[c_idx, r_elb]))), 1),
    ]
    acorr_lr = correlation(feet_pos, hands_x, poses[c_idx], np.ones(len(c_idx), dtype=bool))
    acorr_fin = [float(x) for x in acorr_lr if np.isfinite(x)]
    f_dy = float(np.median(f_dy_list))
    k_dy = float(np.median(k_dy_list))
    return dict(
        f_dy=round(f_dy, 1),
        k_minus_f=round(k_dy - f_dy, 1),
        hy_max_p50=round(hy_max_p50, 1),
        shy_max_p50=round(shy_max_p50, 1),
        sh_yaw_lr=[round(float(np.median(shy_l)), 1), round(float(np.median(shy_r)), 1)],
        sw95=round(sw95, 1),
        kn95=round(kn95, 1),
        tp=round(float(np.median(tp_list)), 1),
        hand_lr_bias_cm=round(float(np.median(h_lr_list)), 1),
        anti_corr=round(float(np.mean(acorr_fin)), 2) if acorr_fin else None,
        anti_corr_lr=[round(float(x), 2) if np.isfinite(x) else None for x in acorr_lr],
        shp_amp=shp_amp,
        elb=elb,
    )


def eval_one(item):
    label, ckpt_path = item
    t0 = time.time()
    model, c, feet = gait.scene()
    names = c.layout["joint_names"]
    geo = Geometry(names)
    mapping = np.r_[np.arange(7), c.qpos]
    session = ReferenceEvaluator(onnx.load(str(Path(ckpt_path) / "policy_velocity.onnx")))

    out = dict(checkpoint=label, speed_grid={}, combined_nav={}, friction={}, pushes={}, contacts_200hz={}, line_feedback_on={})

    # 1. 10-speed grid
    for spd in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.25, 2.00):
        goals, phases = make_cmd_schedule([spd, 0.0, 0.0], stand_s=1.0, ramp_s=1.5, cruise_s=5.0, stop_s=2.5)
        res = run_sim(model, c, feet, session, goals)
        n = len(res["velocity"])
        ph = phases[:n]
        cruise = ph == "cruise"
        vx = res["velocity"][:, 0]
        avg_vx = uniform_filter1d(vx, FPS // 2, mode="nearest") if n >= 2 else vx
        d0_yaw = heading(res["qpos"][0, 3:7])
        side_vec = np.array([-np.sin(d0_yaw), np.cos(d0_yaw)])
        lat_max = float(np.abs((res["qpos"][:, :2] - res["qpos"][0, :2]) @ side_vec).max())
        c_idx = np.flatnonzero(cruise)
        if len(c_idx) > FPS:
            c_idx = c_idx[FPS // 2 :]
        row = dict(
            ok=not res["fell"],
            settled=is_settled(res),
            vx_mean=round(float(vx[c_idx].mean()), 3) if len(c_idx) else None,
            vx_mae=round(float(np.abs(avg_vx[c_idx] - spd).mean()), 3) if len(c_idx) else None,
            lat_max=round(lat_max, 3),
        )
        row.update(analyze_speed_pose(geo, names, mapping, res, phases))
        out["speed_grid"][f"{spd:.2f}"] = row

    # 2. 12 omni / composite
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
    for cname, cmd in nav_cases:
        goals, phases = make_cmd_schedule(cmd, stand_s=1.0, ramp_s=1.5, cruise_s=4.0, stop_s=2.5)
        res = run_sim(model, c, feet, session, goals)
        n = len(res["velocity"])
        c_idx = np.flatnonzero(phases[:n] == "cruise")
        if len(c_idx) > FPS:
            c_idx = c_idx[FPS // 2 :]
        if len(c_idx):
            active = [i for i, v in enumerate(cmd) if abs(v) > 1e-6]
            mae = float(np.mean([np.abs(uniform_filter1d(res["velocity"][:, i], FPS // 2, mode="nearest")[c_idx] - cmd[i]).mean() for i in active]))
        else:
            mae = None
        out["combined_nav"][cname] = dict(ok=not res["fell"], settled=is_settled(res), mae=round(mae, 3) if mae is not None else None)

    # 3. 3 friction levels (0.30 m/s)
    for mu in (0.45, 0.80, 1.20):
        goals, phases = make_cmd_schedule([0.30, 0.0, 0.0], stand_s=1.0, ramp_s=1.5, cruise_s=5.0, stop_s=2.5)
        res = run_sim(model, c, feet, session, goals, friction=mu)
        n = len(res["velocity"])
        c_idx = np.flatnonzero(phases[:n] == "cruise")
        if len(c_idx) > FPS:
            c_idx = c_idx[FPS // 2 :]
        vx = uniform_filter1d(res["velocity"][:, 0], FPS // 2, mode="nearest") if n >= 2 else res["velocity"][:, 0]
        mae = float(np.abs(vx[c_idx] - 0.30).mean()) if len(c_idx) else None
        out["friction"][f"mu_{mu:.2f}"] = dict(ok=not res["fell"], settled=is_settled(res), mae=round(mae, 3) if mae is not None else None)

    # 4. 6 push impulses at t = 4.0 s during 0.30 m/s cruise
    push_cases = [
        ("lat_+0.35", (0.0, 0.35)),
        ("lat_-0.35", (0.0, -0.35)),
        ("fwd_+0.40", (0.40, 0.0)),
        ("bwd_-0.40", (-0.40, 0.0)),
        ("lat_+0.50", (0.0, 0.50)),
        ("lat_-0.50", (0.0, -0.50)),
    ]
    for pname, dv in push_cases:
        goals, phases = make_cmd_schedule([0.30, 0.0, 0.0], stand_s=1.0, ramp_s=1.5, cruise_s=5.5, stop_s=2.5)
        res = run_sim(model, c, feet, session, goals, push=(round(4.0 * FPS), dv))
        out["pushes"][pname] = dict(
            ok=not res["fell"],
            settled=is_settled(res),
            max_tilt=round(float(res["tilt"].max()), 1) if len(res["tilt"]) else None,
        )

    # 5. 200 Hz physical self-collision on slow & long-030 (heading 0)
    for rname in ("slow", "long-030"):
        goals, phases = schedule(ROUTES[rname])
        res = run_sim(model, c, feet, session, goals, track_contacts=True)
        out["contacts_200hz"][rname] = res["contacts_200hz"]

    # 6. Closed-loop straight-line feedback on slow & long-030 (heading 0)
    for rname in ("slow", "long-030"):
        goals, phases = schedule(ROUTES[rname])
        with np.load(cfg["inputs"]["standing_pose"]) as stance:
            d0 = gait.load_start(model, c, stance, 0, False)
        mujoco.mj_forward(model, d0)
        fb = StraightLineFeedback(d0, 0.10)
        res = run_sim(model, c, feet, session, goals, command_filter=fb)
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
    items = [("parent-1k", PARENT_CKPT)] + [
        (f"step-{s:06d}", CKPT_DIR / f"step-{s:06d}")
        for s in (500, 1000, 1500, 2000, 2500, 3000)
    ]
    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(items)) as ex:
        for label, data in ex.map(eval_one, items):
            results[label] = data
    out_path = EVAL_DIR / "压力测试与接触统计.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
