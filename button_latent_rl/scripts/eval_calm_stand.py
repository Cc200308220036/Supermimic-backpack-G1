"""评测稳定站姿与轻配合模型在原生 MuJoCo 下的摆动指标、网格泛化与同视角对比视频。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from env.arm_trajectory import ArmTrajectory
from env.task_state import Stage
from scripts.eval_sim2sim_grid import CONTROL_PERIOD_S, NativeTrial
from scripts.record_demo import PHASES, camera

ROOT = Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "runs/standing-form-14500"
CAL_POINTS = (
    (0.486, -0.035, 0.005),
    (0.400, -0.070, 0.522),
    (0.486, 0.120, 0.005),
)


def quat_to_rpy_deg(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.rad2deg(np.stack((roll, pitch, yaw), axis=-1))


def sway_metrics(model, pos_idx, q_traj, stage_arr=None, env_arr=None):
    T = len(q_traj)
    data = mujoco.MjData(model)
    pelvis_id = model.body("robot/pelvis").id
    torso_id = model.body("robot/torso_link").id
    pelvis_pos = np.zeros((T, 3))
    pelvis_rpy = np.zeros((T, 3))
    torso_rpy = np.zeros((T, 3))
    for k in range(T):
        data.qpos[:] = q_traj[k]
        mujoco.mj_kinematics(model, data)
        pelvis_pos[k] = data.xpos[pelvis_id]
        pq, tq = np.empty(4), np.empty(4)
        mujoco.mju_mat2Quat(pq, data.xmat[pelvis_id])
        mujoco.mju_mat2Quat(tq, data.xmat[torso_id])
        pelvis_rpy[k] = quat_to_rpy_deg(pq)
        torso_rpy[k] = quat_to_rpy_deg(tq)
    joints = np.rad2deg(q_traj[:, pos_idx])
    pel_dp = (pelvis_pos - pelvis_pos[0]) * 1000.0
    pel_xy_p2p = np.ptp(pelvis_pos[:, :2], axis=0) * 1000.0
    pel_xy_path = float(
        np.linalg.norm(np.diff(pelvis_pos[:, :2], axis=0), axis=1).sum() * 1000.0
    )
    pel_rpy_p2p = np.ptp(pelvis_rpy, axis=0)
    tor_rpy_p2p = np.ptp(torso_rpy, axis=0)
    waist_p2p = np.ptp(joints[:, 12:15], axis=0)
    leg_path = float(np.abs(np.diff(joints[:, :12], axis=0)).sum() / 12.0)
    r_arm_acc = float(
        np.sqrt((np.diff(joints[:, 22:29], n=2, axis=0) ** 2).mean())
    )
    waist_acc = float(
        np.sqrt((np.diff(joints[:, 12:15], n=2, axis=0) ** 2).mean())
    )
    quiet_pel_y = 0.0
    if env_arr is not None and len(env_arr) == T:
        quiet = np.asarray(env_arr) < 0.05
        if quiet.any():
            quiet_pel_y = float(np.abs(pel_dp[quiet, 1]).max())
    return dict(
        pelvis_x_p2p_mm=round(float(pel_xy_p2p[0]), 1),
        pelvis_y_p2p_mm=round(float(pel_xy_p2p[1]), 1),
        pelvis_xy_path_mm=round(pel_xy_path, 1),
        pelvis_roll_p2p_deg=round(float(pel_rpy_p2p[0]), 2),
        pelvis_pitch_p2p_deg=round(float(pel_rpy_p2p[1]), 2),
        pelvis_yaw_p2p_deg=round(float(pel_rpy_p2p[2]), 2),
        pelvis_yaw_min_deg=round(float((pelvis_rpy[:, 2] - pelvis_rpy[0, 2]).min()), 2),
        pelvis_yaw_max_deg=round(float((pelvis_rpy[:, 2] - pelvis_rpy[0, 2]).max()), 2),
        torso_roll_p2p_deg=round(float(tor_rpy_p2p[0]), 2),
        torso_pitch_p2p_deg=round(float(tor_rpy_p2p[1]), 2),
        torso_yaw_p2p_deg=round(float(tor_rpy_p2p[2]), 2),
        waist_p2p_deg=[round(float(v), 2) for v in waist_p2p],
        leg_path_deg=round(leg_path, 1),
        right_arm_rms_accel_deg=round(r_arm_acc, 3),
        waist_rms_accel_deg=round(waist_acc, 3),
        quiet_pelvis_abs_y_max_mm=round(quiet_pel_y, 1),
    )


def evaluate_point(trial, ref_env, point, mode="force", keep_trace=False):
    qs, stages, u_norms, envs = [], [], [], []
    orig_fwd = trial.policy.step.forward
    orig_jt = trial.policy.joint_targets
    target_t = torch.tensor([point], dtype=torch.float32)

    def wrapped_fwd(
        history, goal, rel_rot, prev_smooth, drive_fraction=None, anchor_goal=None
    ):
        a = trial.policy.step.action
        norm = a.obs_normalizer(history).flatten(1)
        residual = trial.policy.step.actor.mlp(
            torch.cat((trial.policy.step.actor.projection(norm), goal), 1)
        )
        u_norms.append(float(residual.norm().item()))
        return orig_fwd(
            history, goal, rel_rot, prev_smooth, drive_fraction, anchor_goal
        )

    def wrapped_jt(sensor, goal, rotation, stage, age, geometry=None):
        ph = ref_env.phase(target_t, stage, age)
        envs.append(float(ref_env.reach_envelope(target_t, stage, ph).item()))
        return orig_jt(sensor, goal, rotation, stage, age, geometry)

    trial.policy.step.forward = wrapped_fwd
    trial.policy.joint_targets = wrapped_jt

    def capture(data, tm, st, *rest):
        qs.append(data.qpos.copy())
        stages.append(int(st))

    try:
        res = trial.run(point, mode, on_frame=capture)
    finally:
        trial.policy.step.forward = orig_fwd
        trial.policy.joint_targets = orig_jt

    q_arr = np.array(qs)
    st_arr = np.array(stages)
    sway = sway_metrics(trial.model, trial.pos, q_arr, st_arr, np.array(envs[: len(q_arr)]))
    row = dict(
        **res,
        **sway,
        mean_u_norm=round(float(np.mean(u_norms)) if u_norms else 0.0, 2),
        max_u_norm=round(float(np.max(u_norms)) if u_norms else 0.0, 2),
    )
    if keep_trace:
        return row, dict(q=q_arr, st=st_arr)
    return row


def suite_points(suite):
    if suite == "cal":
        return list(CAL_POINTS)
    if suite == "grid":
        return list(
            product(
                np.linspace(0.28, 0.58, 4),
                np.linspace(-0.35, 0.25, 5),
                np.linspace(-0.35, 0.60, 7)[2:],
            )
        )
    path = ROOT / f"runs/support-13270/{suite}-14500-force.json"
    data = json.loads(path.read_text())
    return [(r["x_m"], r["y_m"], r["z_m"]) for r in data["records"]]


_WORKER_TRIAL = None
_WORKER_REF = None
_WORKER_MODE = None


def _init_worker(checkpoint, mode, arm_friction, arm_bias):
    global _WORKER_TRIAL, _WORKER_REF, _WORKER_MODE
    torch.set_num_threads(1)
    _WORKER_TRIAL = NativeTrial(
        checkpoint,
        firm_stop=True,
        arm_friction_nm=arm_friction,
        arm_bias_nm=arm_bias,
    )
    _WORKER_REF = ArmTrajectory("cpu", calm_stand=True)
    _WORKER_MODE = mode


def _run_worker(point):
    return evaluate_point(_WORKER_TRIAL, _WORKER_REF, list(point), _WORKER_MODE)


def summarize(rows):
    n = len(rows)
    return dict(
        points=n,
        completed=sum(bool(r["success"]) for r in rows),
        pressed=sum(bool(r["physical_press"]) for r in rows),
        wall_hits=sum(bool(r["wall_hit"]) for r in rows),
        falls=sum(r["end"] == "fall" for r in rows),
        over30_foot=sum(r["max_foot_mm"] > 30.0 for r in rows),
        foot_mean_mm=round(float(np.mean([r["max_foot_mm"] for r in rows])), 1),
        foot_max_mm=round(float(np.max([r["max_foot_mm"] for r in rows])), 1),
        pelvis_y_p2p_mean_mm=round(
            float(np.mean([r["pelvis_y_p2p_mm"] for r in rows])), 1
        ),
        pelvis_y_p2p_max_mm=round(
            float(np.max([r["pelvis_y_p2p_mm"] for r in rows])), 1
        ),
        pelvis_xy_path_mean_mm=round(
            float(np.mean([r["pelvis_xy_path_mm"] for r in rows])), 1
        ),
        pelvis_pitch_p2p_mean_deg=round(
            float(np.mean([r["pelvis_pitch_p2p_deg"] for r in rows])), 2
        ),
        pelvis_yaw_p2p_mean_deg=round(
            float(np.mean([r["pelvis_yaw_p2p_deg"] for r in rows])), 2
        ),
        torso_yaw_p2p_mean_deg=round(
            float(np.mean([r["torso_yaw_p2p_deg"] for r in rows])), 2
        ),
        quiet_pelvis_y_mean_mm=round(
            float(np.mean([r["quiet_pelvis_abs_y_max_mm"] for r in rows])), 1
        ),
        right_arm_rms_accel_mean_deg=round(
            float(np.mean([r["right_arm_rms_accel_deg"] for r in rows])), 3
        ),
        waist_rms_accel_mean_deg=round(
            float(np.mean([r["waist_rms_accel_deg"] for r in rows])), 3
        ),
        mean_u_norm=round(float(np.mean([r["mean_u_norm"] for r in rows])), 2),
    )


def render_compare_video(new_weights, baseline_weights, output_mp4):
    torch.set_num_threads(1)
    ref_env = ArmTrajectory("cpu", calm_stand=True)
    t_base = NativeTrial(baseline_weights, firm_stop=True)
    t_new = NativeTrial(new_weights, firm_stop=True)
    m = t_new.model
    m.geom_rgba[t_new.wall] = (0.27, 0.36, 0.41, 0.16)
    m.geom_rgba[t_new.cap] = (1.0, 0.42, 0.04, 1.0)
    m.vis.headlight.ambient[:] = 0.52

    cw, ch = 416, 490
    width, height = cw * 3, 610
    fps = round(1 / CONTROL_PERIOD_S)
    cam = camera((0.12, 0.0, 0.72), 2.58, 132)
    cam.elevation = -6
    font_path = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "Noto Sans CJK SC"], text=True
    ).strip()
    fonts = {sz: ImageFont.truetype(font_path, sz) for sz in (18, 21, 25)}
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    names = [
        "参考轨迹 · 逐帧回放",
        f"旧模型 · {t_base.policy.step.iteration:,} 轮",
        f"新方案 · {t_new.policy.step.iteration:,} 轮",
    ]
    traces = []
    for i in range(2):
        ref = np.load(REF_DIR / f"ref-{i}.npz")
        pt = ref["point"].tolist()
        _, tr_base = evaluate_point(t_base, ref_env, pt, "force", keep_trace=True)
        _, tr_new = evaluate_point(t_new, ref_env, pt, "force", keep_trace=True)
        traces.append((ref, tr_base, tr_new))

    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        with mujoco.Renderer(m, height=ch, width=cw) as renderer:
            for i, (key, (ref, tr_base, tr_new)) in enumerate(
                zip(("中位", "高位"), traces)
            ):
                groups = [ref, tr_base, tr_new]
                states = [t_new.start_scene(ref["point"])[0] for _ in groups]
                events = ref["events"]
                max_len = max(len(g["q"]) for g in groups)
                # 另存抬手前静止段和按压峰帧静图，便于直观对比。
                still_ticks = {int(events[0] // 2): "quiet", int(events[1]): "press"}
                for n in range(1, max_len + 1):
                    im = Image.new("RGB", (width, height), "#10222c")
                    draw = ImageDraw.Draw(im)
                    t_s = n / fps
                    draw.text(
                        (16, 9),
                        f"原地按键   /   {key}      {t_s:.2f} 秒",
                        font=fonts[25],
                        fill="#eaf3f3",
                    )
                    draw.text(
                        (width - 260, 13),
                        "同步时间   ·   1 倍速",
                        font=fonts[21],
                        fill="#afc6cc",
                    )
                    for j, (g, state) in enumerate(zip(groups, states)):
                        samples = g["q"]
                        idx = min(n if j == 0 else n - 1, len(samples) - 1)
                        state.qpos[:] = samples[idx]
                        mujoco.mj_forward(m, state)
                        renderer.update_scene(state, camera=cam)
                        im.paste(Image.fromarray(renderer.render()), (cw * j, 53))
                        x = cw * j + 14
                        draw.text((x, 553), names[j], font=fonts[21], fill="#e6efec")
                        if j == 0:
                            st_txt = (
                                "参考结束"
                                if n >= events[-1]
                                else "收手"
                                if n >= events[2]
                                else "推按"
                                if n >= events[0]
                                else "抬手"
                            )
                        else:
                            st_txt = (
                                "回合结束" if n >= len(samples) else PHASES[g["st"][idx]]
                            )
                        draw.text((x + 245, 555), st_txt, font=fonts[18], fill="#8ddac1")
                    if n in still_ticks:
                        im.save(
                            output_mp4.with_name(
                                f"{output_mp4.stem}-{i}-{still_ticks[n]}.jpg"
                            ),
                            quality=92,
                        )
                    encoder.stdin.write(im.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("视频编码失败")
    finally:
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path, help="输出 JSON 路径")
    p.add_argument(
        "--suite",
        choices=("cal", "grid", "holdout", "corners"),
        default="cal",
    )
    p.add_argument("--mode", choices=("force", "travel"), default="force")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--compare-video", type=Path, help="输出三栏 1 倍速对比视频 .mp4")
    p.add_argument(
        "--baseline",
        type=Path,
        default=REF_DIR / "return-14650.pt",
        help="对比视频中间栏使用的旧权重",
    )
    p.add_argument(
        "--arm-friction",
        nargs=4,
        type=float,
        metavar=("SH_P", "SH_R", "SH_Y", "ELBOW"),
        help="注入右臂肩三轴与肘的库仑摩擦阻力（Nm，未告知反力估算器）",
    )
    p.add_argument(
        "--arm-bias",
        nargs=4,
        type=float,
        metavar=("SH_P", "SH_R", "SH_Y", "ELBOW"),
        help="注入右臂肩三轴与肘的恒定偏置外力矩（Nm，未告知反力估算器）",
    )
    args = p.parse_args()
    pts = suite_points(args.suite)
    if args.workers > 1 and len(pts) > 3:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(args.checkpoint, args.mode, args.arm_friction, args.arm_bias),
        ) as pool:
            rows = list(pool.map(_run_worker, pts))
    else:
        torch.set_num_threads(1)
        trial = NativeTrial(
            args.checkpoint,
            firm_stop=True,
            arm_friction_nm=args.arm_friction,
            arm_bias_nm=args.arm_bias,
        )
        ref_env = ArmTrajectory("cpu", calm_stand=True)
        rows = [evaluate_point(trial, ref_env, list(pt), args.mode) for pt in pts]
    summary = summarize(rows)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    report = dict(
        checkpoint=str(args.checkpoint.resolve()),
        iteration=int(saved["iteration"]),
        suite=args.suite,
        mode=args.mode,
        arm_friction_nm=args.arm_friction,
        arm_bias_nm=args.arm_bias,
        summary=summary,
        records=rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(iteration=report["iteration"], suite=args.suite, **summary), indent=2))
    if args.compare_video is not None:
        render_compare_video(args.checkpoint, args.baseline, args.compare_video)
        print("已写出对比视频", args.compare_video)


if __name__ == "__main__":
    main()
