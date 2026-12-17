"""方案 B（motion-084000-stiff-robust-20261215）底座全量对比评测脚本。

100% 隔离只读评测，绝不修改任何已有权重或上游源码。
对比对象：
  - old_084000_soft : 原 084000 (iter-083999) + 原偏软 PD
  - old_084000_stiff: 原 084000 (iter-083999) + 新甜点硬 PD（对照：不微调直接提刚度的后果）
  - step-005000 / step-010000 / step-012500 / step-015000 : 新底座 + 新甜点硬 PD

三大评测套件：
  Suite 1: 官方 48 段参考动作跟踪（走路12 + 跑步12 + 重心转移8 + 按键示范16，纯净环境）
  Suite 2: 真机 Sim2Real 按键专项压力测试（在 16 段按键示范上）：
      2A) 1 拍 20ms 动作延迟 + 真实关节干摩擦
      2B) 右手 20N 持续推力 (1.0s) + 0.04s 骤卸（重点测按完腰部俯仰反弹与角速度）
      2C) OOD 右臂重算轨迹跟踪（肩俯仰+0.25rad/肩滚转-0.15rad/肘+0.20rad，测右臂跟手度）
  Suite 3: 官方 11 场景视觉闭环墙面按键（5 正中/近远 + 6 横移 ±15cm）
      + 3B 硬按钮+真实干摩擦真机模拟（5 正中场景，弹簧 500 N/m + 臂 0.50 Nm 干摩擦）
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

EXP_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
WS = EXP_DIR.parent
G1_WORK = WS / "G1_work"

# 隔离导入：优先加载本实验目录 src + G1_work + mjlab_research
for p in (
    str(EXP_DIR / "src"),
    str(WS / "official-upstream/mjlab_research/src"),
    str(G1_WORK),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from deploy.play_official_comparison import REPORTS, RUN  # noqa: E402
from supermimic.runners.supermimic_runner import (  # noqa: E402
    SuperMimicRunnerCfg,
    build_actor,
    build_world_model,
)
from supermimic.scripts.train_utils import create_env, setup_device  # noqa: E402
from supermimic.tasks.robust_base import configure_robust_base_env, load_robust_base_cfg  # noqa: E402
from supermimic.tasks.task_spec import build_actor_obs_td  # noqa: E402
from training.p4_config import make_env_cfg  # noqa: E402
from training.p4_runner import PhysicalRecorder  # noqa: E402
from evaluation.fs3_rollout import paper_startup_conditions, set_startup_conditions  # noqa: E402


DESIGN_PATH = EXP_DIR / "design.json"
DESIGN = load_robust_base_cfg(DESIGN_PATH)

OLD_084000_ACTOR = (
    RUN
    / "official-motion-only-proprio10-encoder-fix-200000/checkpoints/iter-083999/actor.pt"
)
STEP2_CKPT_DIR = EXP_DIR / "logs/SuperMimic-GenCoord-G1/2026-12-16_23-40-24/checkpoints"

CANDIDATES = [
    ("old_084000_soft", OLD_084000_ACTOR, False),
    ("old_084000_stiff", OLD_084000_ACTOR, True),
    ("step-005000", STEP2_CKPT_DIR / "step-005000/actor.pt", True),
    ("step-010000", STEP2_CKPT_DIR / "step-010000/actor.pt", True),
    ("step-012500", STEP2_CKPT_DIR / "step-012500/actor.pt", True),
    ("step-015000", STEP2_CKPT_DIR / "step-015000/actor.pt", True),
]

RIGHT_ARM_NAMES = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


def make_actor_cfg() -> SuperMimicRunnerCfg:
    return SuperMimicRunnerCfg(
        actor_obs="proprio",
        history_length=10,
        slot_mix={"motion": 1.0, "velocity": 0.0},
    )


def apply_design_pd_to_mjmodel(model: mujoco.MjModel, c, use_stiff: bool, add_friction: bool = False) -> None:
    """将 design.json 的甜点 PD（或原软 PD）写入 MuJoCo MjModel。"""
    # 先保存原始值（首次调用挂到 model 外部缓存）
    if not hasattr(c, "_orig_gainprm"):
        c._orig_gainprm = model.actuator_gainprm.copy()
        c._orig_biasprm = model.actuator_biasprm.copy()
        c._orig_fric = model.dof_frictionloss.copy()

    model.actuator_gainprm[:] = c._orig_gainprm
    model.actuator_biasprm[:] = c._orig_biasprm
    model.dof_frictionloss[:] = c._orig_fric

    if use_stiff:
        act_cfg = DESIGN["actuators"]
        for i in range(model.nu):
            act_name = model.actuator(i).name.removeprefix("robot/")
            for gname, g in act_cfg.items():
                if not isinstance(g, dict) or "joint_patterns" not in g:
                    continue
                if any(re.fullmatch(pat, act_name) for pat in g["joint_patterns"]):
                    kp = float(g["stiffness"])
                    kd = float(g["damping"])
                    model.actuator_gainprm[i, 0] = kp
                    model.actuator_biasprm[i, 1] = -kp
                    model.actuator_biasprm[i, 2] = -kd
                    break

    if add_friction:
        joint_names = c.layout["joint_names"]
        for idx, jname in enumerate(joint_names):
            dof = c.qvel[idx]
            if any(p in jname for p in ("shoulder", "elbow")):
                model.dof_frictionloss[dof] = 0.50
            elif "wrist" in jname:
                model.dof_frictionloss[dof] = 0.12
            else:
                model.dof_frictionloss[dof] = 0.15


def build_tracking_env(clips, limits, protocol, use_stiff: bool, device):
    dt = protocol["control_step_s"]
    env_cfg = make_env_cfg(
        {
            "robot_xml": str(WS / "g1_backpack_mjlab/xmls/g1.xml"),
            "seed": 42,
            "mujoco_solver": protocol["mujoco_solver"],
            "motion_sampling_mode": "start",
        },
        clips,
        episode_length_s=math.nextafter(max(limits) * dt, 0.0),
        recorder=PhysicalRecorder,
    )
    if use_stiff:
        # 只应用名义 PD（不启用随机化 DR，保持确定性可复现对比）
        pd_only_design = {"actuators": DESIGN["actuators"], "dr": {}}
        configure_robust_base_env(env_cfg, pd_only_design)
    base = create_env(env_cfg, len(clips), device)
    set_startup_conditions(base.unwrapped, paper_startup_conditions(base.unwrapped))
    return base


def set_gpu_friction(env, enabled: bool) -> None:
    robot = env.scene["robot"]
    joint_names = list(robot.joint_names)
    dofs = robot.indexing.joint_v_adr
    fric = torch.zeros(len(joint_names), device=env.device, dtype=torch.float32)
    if enabled:
        for i, name in enumerate(joint_names):
            if any(p in name for p in ("shoulder", "elbow")):
                fric[i] = 0.55
            elif "wrist" in name:
                fric[i] = 0.15
            else:
                fric[i] = 0.20
    env.sim.model.dof_frictionloss[:, dofs] = fric.unsqueeze(0)


@torch.inference_mode()
def run_tracking_eval(
    base,
    rep,
    actor,
    clips,
    limits,
    protocol,
    *,
    delay_steps: int = 0,
    push_20n: bool = False,
    ood_rarm: bool = False,
):
    env = base.unwrapped
    command = env.command_manager.get_term("motion")
    recorder = env.recorder_manager.get_term("p4_terminal")
    robot = env.scene["robot"]
    n_clips = len(clips)
    ids = torch.arange(n_clips, device=base.device)
    starts = torch.tensor([clip["start"] for clip in clips], device=base.device)
    lengths = torch.tensor([clip["frames"] for clip in clips], device=base.device)
    assert torch.equal(starts + lengths, command.motion.motion_ends)

    jnames = list(command.motion.fk.joint_names)
    rarm_ids = torch.tensor([jnames.index(n) for n in RIGHT_ARM_NAMES], device=base.device)
    waist_pitch_id = jnames.index("waist_pitch_joint")
    waist_roll_id = jnames.index("waist_roll_joint")
    hand_body_id = int(robot.find_bodies(("right_wrist_yaw_link",))[0][0])

    base.reset()
    command.set_time_steps(ids, starts)
    command._write_reference_state_to_sim(
        ids,
        command.body_pos_w[:, 0],
        command.body_quat_w[:, 0],
        command.body_lin_vel_w[:, 0],
        command.body_ang_vel_w[:, 0],
        command.joint_pos,
        command.joint_vel,
    )
    env.scene.write_data_to_sim()
    env.sim.forward()
    command.update_relative_body_poses()
    env.sim.sense()
    env.observation_manager.compute(update_history=True, env_ids=ids)
    env.episode_length_buf.copy_(
        env.max_episode_length - torch.tensor(limits, device=base.device)
    )
    obs = base.get_observations()

    active = torch.ones_like(ids, dtype=torch.bool)
    steps = torch.zeros_like(ids)
    returns = torch.zeros_like(ids, dtype=torch.float64)
    pelvis = torch.zeros_like(returns)
    joint_err_sum = torch.zeros_like(returns)
    rarm_err_sum = torch.zeros_like(returns)
    act_rate_sum = torch.zeros_like(returns)
    act_jerk_sum = torch.zeros_like(returns)
    act_jerk_steps = torch.zeros_like(ids)
    waist_pr_vel_sq = torch.zeros_like(returns)

    # 20N push + sudden unload tracking
    push_start = (lengths.float() * 0.35).long().clamp(min=25)
    push_end = (push_start + 50).minimum(lengths - 35)  # 1.0s sustained push
    unload_end = push_end + 2  # 0.04s sudden unload
    post_end = (unload_end + 40).minimum(lengths)  # 0.8s post-unload observation
    push_rarm_err = torch.zeros_like(returns)
    push_rarm_cnt = torch.zeros_like(ids)
    post_wp_peak = torch.zeros_like(returns)
    post_wp_vel_peak = torch.zeros_like(returns)

    # OOD shifted right-arm tracking
    ood_delta = torch.zeros(len(jnames), device=base.device)
    ood_delta[jnames.index("right_shoulder_pitch_joint")] = 0.25
    ood_delta[jnames.index("right_shoulder_roll_joint")] = -0.15
    ood_delta[jnames.index("right_elbow_joint")] = 0.20
    ood_start = (lengths.float() * 0.25).long().clamp(min=20)
    ood_end = (lengths.float() * 0.80).long().clamp(min=ood_start + 30)
    ood_err_sum = torch.zeros_like(returns)
    ood_base_err_sum = torch.zeros_like(returns)
    ood_cnt = torch.zeros_like(ids)

    terms = env.termination_manager.active_terms
    flags = torch.zeros(len(terms), n_clips, device=base.device, dtype=torch.bool)
    history = None
    prev_action = torch.zeros((n_clips, 29), device=base.device)
    prev2_action = torch.zeros((n_clips, 29), device=base.device)
    action_queue: list[torch.Tensor] = []

    zero_wrench = torch.zeros((n_clips, 1, 3), device=base.device)
    motion = command.motion
    goal_offsets = torch.arange(10, device=base.device) * 5  # GOAL_FRAME_STRIDE=5, 10 frames

    for t in range(max(limits)):
        before = command.time_steps.clone()
        full = obs["full_state"]
        sensor = obs["actor"].clone()
        if delay_steps > 0 and t > 0:
            sensor[:, -29:] = prev_action
        if history is None:
            history = sensor[:, None].repeat(1, actor.history_length, 1)
        else:
            history = torch.cat((history[:, 1:], sensor[:, None]), dim=1)

        _, goal = rep.compute_wm_goal(motion, before, rep.extract_aux_state(full))

        if ood_rarm:
            # 对未来 10 帧 goal_motion 的关节位置部分 (前 10*29=290 维) 平滑叠加 OOD 偏移
            # goal_motion 布局: [10*(joint_pos(29) + joint_vel(29)), anchor_ori_rot6d(10*6)] = 640 维
            # 先确认 goal[:, :580] 中每帧前 29 维是 joint_pos
            f_idx = before[:, None] + goal_offsets[None, :]  # (N, 10)
            rel = (f_idx - starts[:, None]).float()
            ramp_in = ((rel - ood_start[:, None].float()) / 15.0).clamp(0.0, 1.0)
            ramp_out = ((ood_end[:, None].float() - rel) / 15.0).clamp(0.0, 1.0)
            s = torch.minimum(ramp_in, ramp_out)
            w = s * s * (3.0 - 2.0 * s)  # smoothstep (N, 10)
            goal = goal.clone()
            jblock = goal[:, : 10 * 58].view(n_clips, 10, 58)
            jblock[:, :, :29] = jblock[:, :, :29] + w.unsqueeze(-1) * ood_delta.view(1, 1, 29)
            goal[:, : 10 * 58] = jblock.reshape(n_clips, 10 * 58)

        action = actor(build_actor_obs_td({"motion": goal}, history))

        if delay_steps > 0:
            action_queue.append(action.clone())
            if len(action_queue) > delay_steps:
                exec_action = action_queue.pop(0)
            else:
                exec_action = action_queue[0]
        else:
            exec_action = action

        if push_20n:
            f_now = torch.zeros((n_clips, 1, 3), device=base.device)
            in_hold = (t >= push_start) & (t < push_end)
            in_unload = (t >= push_end) & (t < unload_end)
            unload_frac = (1.0 - (t - push_end).float() / 2.0).clamp(0.0, 1.0)
            fx = torch.where(in_hold, -20.0, torch.where(in_unload, -20.0 * unload_frac, 0.0))
            f_now[:, 0, 0] = fx
            robot.write_external_wrench_to_sim(f_now, zero_wrench, body_ids=[hand_body_id])
        else:
            robot.write_external_wrench_to_sim(zero_wrench, zero_wrench, body_ids=[hand_body_id])

        recorder.terminal = None
        obs, reward, done, _ = base.step(exec_action)
        current = obs["full_state"][:, :36].clone()
        current_vel = obs["full_state"][:, 36:].clone()
        if recorder.terminal is not None:
            current[done.bool()] = recorder.terminal["qpos"]

        ref = (before + 1).minimum(starts + lengths - 1).maximum(starts)
        q_cur = current[:, 7:36]
        qd_cur = current_vel[:, 6:35]
        q_ref = motion.joint_pos[ref]

        steps += active
        returns += torch.where(active, reward, 0)
        xy_error = (current[:, :2] - motion.root_pos_w[ref, :2]).norm(dim=-1)
        q_error = (q_cur - q_ref).abs().mean(dim=-1)
        rarm_error = (q_cur[:, rarm_ids] - q_ref[:, rarm_ids]).abs().mean(dim=-1)
        pelvis += torch.where(active, xy_error, 0)
        joint_err_sum += torch.where(active, q_error, 0)
        rarm_err_sum += torch.where(active, rarm_error, 0)

        if t >= 1:
            rate = (action - prev_action).norm(dim=-1)
            act_rate_sum += torch.where(active, rate, 0)
        if t >= 2:
            jerk = (action - 2.0 * prev_action + prev2_action).norm(dim=-1)
            act_jerk_sum += torch.where(active, jerk, 0)
            act_jerk_steps += active

        wp_vel = qd_cur[:, waist_pitch_id]
        wr_vel = qd_cur[:, waist_roll_id]
        waist_pr_vel_sq += torch.where(active, 0.5 * (wp_vel**2 + wr_vel**2), 0)

        if push_20n:
            in_hold_m = active & (t >= push_start) & (t < push_end)
            push_rarm_err += torch.where(in_hold_m, rarm_error, 0)
            push_rarm_cnt += in_hold_m
            in_post_m = active & (t >= push_end) & (t < post_end)
            wp_dev = (q_cur[:, waist_pitch_id] - q_ref[:, waist_pitch_id]).abs()
            post_wp_peak = torch.where(in_post_m, torch.maximum(post_wp_peak, wp_dev), post_wp_peak)
            post_wp_vel_peak = torch.where(
                in_post_m, torch.maximum(post_wp_vel_peak, wp_vel.abs()), post_wp_vel_peak
            )

        if ood_rarm:
            in_ood = active & (t >= ood_start + 15) & (t <= ood_end - 15)
            q_target_ood = q_ref[:, rarm_ids] + ood_delta[rarm_ids].unsqueeze(0)
            ood_err = (q_cur[:, rarm_ids] - q_target_ood).abs().mean(dim=-1)
            # 只看有偏移的 3 个关键关节的跟随度
            ood_err_sum += torch.where(in_ood, ood_err, 0)
            ood_base_err_sum += torch.where(in_ood, rarm_error, 0)
            ood_cnt += in_ood

        prev2_action = prev_action.clone()
        prev_action = action.clone()

        ended = active & done.bool()
        for i, term in enumerate(terms):
            flags[i] |= ended & env.termination_manager.get_term(term)
        active &= ~done.bool()

    robot.write_external_wrench_to_sim(zero_wrench, zero_wrench, body_ids=[hand_body_id])
    ceiling = protocol["maximum_reward_per_step"]
    cases = []
    for i, clip in enumerate(clips):
        st = max(1, int(steps[i].item()))
        jst = max(1, int(act_jerk_steps[i].item()))
        end_flags = flags[:, i].tolist()
        final = dict(zip(terms, end_flags, strict=True))
        complete = bool(final["motion_end"] and sum(end_flags) == 1)
        row = dict(
            clip_id=clip["clip_id"],
            task=clip["task"],
            steps=st,
            frames=clip["frames"],
            complete=complete,
            returns=float(returns[i].item() / (ceiling * clip["frames"])),
            pelvis_xy_mae_m=float(pelvis[i].item() / st),
            joint_mae_deg=float(math.degrees(joint_err_sum[i].item() / st)),
            rarm_mae_deg=float(math.degrees(rarm_err_sum[i].item() / st)),
            action_rate=float(act_rate_sum[i].item() / max(1, st - 1)),
            action_jerk=float(act_jerk_sum[i].item() / jst),
            waist_pr_vel_rms_dps=float(math.degrees(math.sqrt(waist_pr_vel_sq[i].item() / st))),
        )
        if push_20n:
            pc = max(1, int(push_rarm_cnt[i].item()))
            row["push_rarm_mae_deg"] = float(math.degrees(push_rarm_err[i].item() / pc))
            row["post_unload_wp_peak_deg"] = float(math.degrees(post_wp_peak[i].item()))
            row["post_unload_wp_vel_peak_dps"] = float(math.degrees(post_wp_vel_peak[i].item()))
        if ood_rarm:
            oc = max(1, int(ood_cnt[i].item()))
            row["ood_rarm_mae_deg"] = float(math.degrees(ood_err_sum[i].item() / oc))
            row["orig_rarm_mae_deg"] = float(math.degrees(ood_base_err_sum[i].item() / oc))
        cases.append(row)

    tasks_present = sorted({c["task"] for c in cases})
    groups = {}
    for task in tasks_present:
        rows = [r for r in cases if r["task"] == task]
        groups[task] = {
            "completed": sum(r["complete"] for r in rows),
            "total": len(rows),
            "return": mean(r["returns"] for r in rows),
            "joint_mae_deg": mean(r["joint_mae_deg"] for r in rows),
            "rarm_mae_deg": mean(r["rarm_mae_deg"] for r in rows),
            "action_rate": mean(r["action_rate"] for r in rows),
            "action_jerk": mean(r["action_jerk"] for r in rows),
            "waist_pr_vel_rms_dps": mean(r["waist_pr_vel_rms_dps"] for r in rows),
        }

    summary = {
        "completed": sum(r["complete"] for r in cases),
        "total": len(cases),
        "return": mean(g["return"] for g in groups.values()),
        "joint_mae_deg": mean(r["joint_mae_deg"] for r in cases),
        "rarm_mae_deg": mean(r["rarm_mae_deg"] for r in cases),
        "action_rate": mean(r["action_rate"] for r in cases),
        "action_jerk": mean(r["action_jerk"] for r in cases),
        "waist_pr_vel_rms_dps": mean(r["waist_pr_vel_rms_dps"] for r in cases),
        "groups": groups,
    }
    if push_20n:
        summary["push_rarm_mae_deg"] = mean(r["push_rarm_mae_deg"] for r in cases)
        summary["post_unload_wp_peak_deg"] = mean(r["post_unload_wp_peak_deg"] for r in cases)
        summary["post_unload_wp_vel_peak_dps"] = mean(r["post_unload_wp_vel_peak_dps"] for r in cases)
    if ood_rarm:
        summary["ood_rarm_mae_deg"] = mean(r["ood_rarm_mae_deg"] for r in cases)
        summary["orig_rarm_mae_deg"] = mean(r["orig_rarm_mae_deg"] for r in cases)
    return summary


def run_visual_buttons_suite(models_to_eval):
    """官方 11 场景视觉闭环按键 + 5 场景硬按钮/真机干摩擦压力测试。"""
    from evaluation import click_wall_button as click
    from evaluation import visual_wall_buttons as visual
    from evaluation.reference_walk import WalkingLibrary

    c, rep, refs, decimation = visual.wall.setup(click.click_scene)
    library = WalkingLibrary(c, RUN / "data/motions.jsonl")
    dimensions = SimpleNamespace(
        representation=rep,
        num_actions=len(c.qpos),
        num_goals=c.config["control"]["observation_widths"]["goal"],
    )
    jnames = c.layout["joint_names"]
    wp_idx = jnames.index("waist_pitch_joint")
    wr_idx = jnames.index("waist_roll_joint")
    rarm_idx = np.array([jnames.index(n) for n in RIGHT_ARM_NAMES])
    btn_jnt_id = c.model.joint(click.BUTTON).id
    orig_btn_stiff = float(c.model.jnt_stiffness[btn_jnt_id])

    heights = (("low", 0.43), ("middle", 0.85), ("high", 1.30))
    front_cases = [(name, height, 1.39, 0.0) for name, height in heights] + [
        ("near", 0.85, 0.80, 0.0),
        ("far", 0.85, 4.00, 0.0),
    ]
    offset_cases = [
        (f"{name}-{side}", height, 1.39, y)
        for name, height in heights
        for side, y in (("left", -0.15), ("right", 0.15))
    ]
    all_11 = front_cases + offset_cases

    actor = build_actor(make_actor_cfg(), dimensions, "cpu").eval()
    actor.set_slot_mix({"motion": 1.0, "velocity": 0.0})

    results_11 = {}
    results_hard5 = {}

    with mujoco.Renderer(c.model, visual.HEIGHT, visual.WIDTH) as renderer:
        for name, weights_path, use_stiff in models_to_eval:
            actor.load_state_dict(
                torch.load(weights_path, weights_only=True, map_location="cpu"), strict=True
            )
            c.session = actor

            # --- 3A: 标准 11 场景 ---
            c.model.jnt_stiffness[btn_jnt_id] = orig_btn_stiff
            apply_design_pd_to_mjmodel(c.model, c, use_stiff=use_stiff, add_friction=False)
            rows_11 = []
            for case, height, distance, lateral in all_11:
                row = _run_one_button_case(
                    c, rep, refs, decimation, library, renderer, click, visual,
                    case, height, distance, lateral, wp_idx, wr_idx, rarm_idx,
                )
                rows_11.append(row)
            front_ok = sum(r["success"] for r in rows_11[:5])
            offset_ok = sum(r["success"] for r in rows_11[5:])
            results_11[name] = _agg_button_rows(rows_11, front_ok, offset_ok)
            print(
                f"[Buttons 11] {name:18s}: {front_ok+offset_ok:2d}/11 (front {front_ok}/5, offset {offset_ok}/6) | "
                f"press_jerk={results_11[name]['press_ctrl_jerk_deg']:.2f}deg  "
                f"wp_p2p={results_11[name]['press_wp_p2p_deg']:.2f}deg  "
                f"wp_vel={results_11[name]['press_wp_vel_peak_dps']:.1f}dps",
                flush=True,
            )

            # --- 3B: 5 正中场景 + 硬按钮(500 N/m) + 真实关节干摩擦(臂0.5Nm) ---
            c.model.jnt_stiffness[btn_jnt_id] = 500.0
            apply_design_pd_to_mjmodel(c.model, c, use_stiff=use_stiff, add_friction=True)
            rows_h5 = []
            for case, height, distance, lateral in front_cases:
                row = _run_one_button_case(
                    c, rep, refs, decimation, library, renderer, click, visual,
                    case, height, distance, lateral, wp_idx, wr_idx, rarm_idx,
                )
                rows_h5.append(row)
            h5_ok = sum(r["success"] for r in rows_h5)
            results_hard5[name] = _agg_button_rows(rows_h5, h5_ok, 0)
            print(
                f"[HardBtn  5] {name:18s}: {h5_ok:2d}/5  | "
                f"press_jerk={results_hard5[name]['press_ctrl_jerk_deg']:.2f}deg  "
                f"wp_p2p={results_hard5[name]['press_wp_p2p_deg']:.2f}deg  "
                f"peak_mm={results_hard5[name]['mean_peak_mm']:.1f}mm",
                flush=True,
            )

    c.model.jnt_stiffness[btn_jnt_id] = orig_btn_stiff
    return results_11, results_hard5


def _run_one_button_case(
    c, rep, refs, decimation, library, renderer, click, visual,
    case, height, distance, lateral, wp_idx, wr_idx, rarm_idx,
):
    c.model.body(click.BUTTON).pos[1:] = [lateral, height]
    c.model.geom(click.BUTTON + "_mount").pos[1:] = [lateral, height]
    start = (click.WALL_X - distance, click.START[1])
    camera = visual.ButtonCamera(renderer, c.model)
    steps = visual.episode_steps(
        c, rep, refs, decimation, library, camera, case, start, click.BUTTON,
        buttons=(click.BUTTON,), align_first=True,
    )
    press_ctrls = []
    press_wp = []
    press_wp_vel = []
    press_wr = []
    all_ctrls = []
    try:
        while True:
            d, _rgb, _pixel, stage, _tgt = next(steps)
            ctrl_now = d.ctrl[c.ctrl].copy()
            all_ctrls.append(ctrl_now)
            if stage == "按键":
                press_ctrls.append(ctrl_now)
                press_wp.append(float(d.qpos[c.qpos[wp_idx]]))
                press_wp_vel.append(float(d.qvel[c.qvel[wp_idx]]))
                press_wr.append(float(d.qpos[c.qpos[wr_idx]]))
    except StopIteration as done:
        res = dict(done.value, case=case, height_m=height, start_distance_m=distance, lateral_m=lateral)

    if len(press_ctrls) >= 4:
        pc = np.asarray(press_ctrls)
        d1 = np.diff(pc, axis=0)
        d2 = np.diff(d1, axis=0)
        res["press_ctrl_rate_deg"] = float(np.degrees(np.linalg.norm(d1, axis=1).mean()))
        res["press_ctrl_jerk_deg"] = float(np.degrees(np.linalg.norm(d2, axis=1).mean()))
        res["press_rarm_jerk_deg"] = float(np.degrees(np.linalg.norm(d2[:, rarm_idx], axis=1).mean()))
        res["press_wp_p2p_deg"] = float(np.degrees(np.ptp(press_wp)))
        res["press_wr_p2p_deg"] = float(np.degrees(np.ptp(press_wr)))
        res["press_wp_vel_peak_dps"] = float(np.degrees(np.max(np.abs(press_wp_vel))))
    else:
        res["press_ctrl_rate_deg"] = float("nan")
        res["press_ctrl_jerk_deg"] = float("nan")
        res["press_rarm_jerk_deg"] = float("nan")
        res["press_wp_p2p_deg"] = float("nan")
        res["press_wr_p2p_deg"] = float("nan")
        res["press_wp_vel_peak_dps"] = float("nan")
    return res


def _safe_mean(vals):
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    return mean(clean) if clean else None


def _agg_button_rows(rows, front_ok, offset_ok):
    return {
        "success": sum(r["success"] for r in rows),
        "total": len(rows),
        "front_success": front_ok,
        "offset_success": offset_ok,
        "mean_trigger_s": _safe_mean([r["trigger_s"] for r in rows if r["success"]]),
        "mean_peak_mm": _safe_mean([r["peak_mm"] for r in rows]),
        "mean_peak_hand_force_n": _safe_mean([r["peak_hand_force_n"] for r in rows]),
        "press_ctrl_rate_deg": _safe_mean([r["press_ctrl_rate_deg"] for r in rows]),
        "press_ctrl_jerk_deg": _safe_mean([r["press_ctrl_jerk_deg"] for r in rows]),
        "press_rarm_jerk_deg": _safe_mean([r["press_rarm_jerk_deg"] for r in rows]),
        "press_wp_p2p_deg": _safe_mean([r["press_wp_p2p_deg"] for r in rows]),
        "press_wr_p2p_deg": _safe_mean([r["press_wr_p2p_deg"] for r in rows]),
        "press_wp_vel_peak_dps": _safe_mean([r["press_wp_vel_peak_dps"] for r in rows]),
        "failed_cases": [f"{r['case']}({r['reason']})" for r in rows if not r["success"]],
        "cases": rows,
    }


def main():
    t0 = time.time()
    torch.set_num_threads(1)
    protocol = json.loads((REPORTS / "conditions.json").read_text())
    all_48_clips = json.loads(Path(protocol["clips"]).read_text())
    assert Counter(c["task"] for c in all_48_clips) == protocol["clip_counts"]
    limits_48 = [c["ordinary_limit_control_steps"] for c in all_48_clips]

    # 提取 16 段按键示范子集（重新映射连续 start）
    button_clips_raw = [c for c in all_48_clips if c["task"] == "button"]
    button_clips = []
    cursor = 0
    for c in button_clips_raw:
        c2 = dict(c)
        c2["start"] = cursor
        cursor += c2["frames"]
        button_clips.append(c2)
    limits_16 = [c["ordinary_limit_control_steps"] for c in button_clips]

    device = setup_device("cuda:0")

    suite1_clean = {}
    suite2a_delay_fric = {}
    suite2b_push20n = {}
    suite2c_ood_rarm = {}

    # 按 soft / stiff 分两组建 GPU 环境（避免反复重建）
    for use_stiff in (False, True):
        group_models = [m for m in CANDIDATES if m[2] == use_stiff]
        if not group_models:
            continue
        tag = "stiff" if use_stiff else "soft"
        print(f"\n===== Suite 1: 48-clip Clean Tracking ({tag} PD) =====", flush=True)
        base48 = build_tracking_env(all_48_clips, limits_48, protocol, use_stiff, device)
        wm48 = build_world_model(make_actor_cfg(), base48, device)
        actor48 = build_actor(make_actor_cfg(), wm48, device).eval()
        actor48.set_slot_mix({"motion": 1.0, "velocity": 0.0})
        try:
            for name, weights_path, _ in group_models:
                actor48.load_state_dict(
                    torch.load(weights_path, weights_only=True, map_location="cpu"), strict=True
                )
                set_gpu_friction(base48.unwrapped, False)
                res = run_tracking_eval(base48, wm48.representation, actor48, all_48_clips, limits_48, protocol)
                suite1_clean[name] = res
                print(
                    f"  {name:18s}: {res['completed']:2d}/48  ret={res['return']:.5f}  "
                    f"jMAE={res['joint_mae_deg']:.2f}deg  rarm={res['rarm_mae_deg']:.2f}deg  "
                    f"rate={res['action_rate']:.3f}  jerk={res['action_jerk']:.3f}  "
                    f"wVel={res['waist_pr_vel_rms_dps']:.1f}dps",
                    flush=True,
                )
        finally:
            base48.close()

        print(f"\n===== Suite 2: 16-Button Sim2Real Stress ({tag} PD) =====", flush=True)
        base16 = build_tracking_env(button_clips, limits_16, protocol, use_stiff, device)
        wm16 = build_world_model(make_actor_cfg(), base16, device)
        actor16 = build_actor(make_actor_cfg(), wm16, device).eval()
        actor16.set_slot_mix({"motion": 1.0, "velocity": 0.0})
        try:
            for name, weights_path, _ in group_models:
                actor16.load_state_dict(
                    torch.load(weights_path, weights_only=True, map_location="cpu"), strict=True
                )
                # 2A: 1-step 20ms delay + real joint friction
                set_gpu_friction(base16.unwrapped, True)
                r2a = run_tracking_eval(
                    base16, wm16.representation, actor16, button_clips, limits_16, protocol,
                    delay_steps=1,
                )
                suite2a_delay_fric[name] = r2a

                # 2B: 20N sustained push (1.0s) + 0.04s sudden unload (+ real friction)
                set_gpu_friction(base16.unwrapped, True)
                r2b = run_tracking_eval(
                    base16, wm16.representation, actor16, button_clips, limits_16, protocol,
                    delay_steps=1, push_20n=True,
                )
                suite2b_push20n[name] = r2b

                # 2C: OOD recalculated right-arm trajectory
                set_gpu_friction(base16.unwrapped, False)
                r2c = run_tracking_eval(
                    base16, wm16.representation, actor16, button_clips, limits_16, protocol,
                    ood_rarm=True,
                )
                suite2c_ood_rarm[name] = r2c

                print(
                    f"  {name:18s}: "
                    f"[2A del+fric] {r2a['completed']:2d}/16 rarm={r2a['rarm_mae_deg']:.2f}deg jerk={r2a['action_jerk']:.3f} | "
                    f"[2B 20N卸力] {r2b['completed']:2d}/16 wpPeak={r2b['post_unload_wp_peak_deg']:.2f}deg wpVel={r2b['post_unload_wp_vel_peak_dps']:.1f}dps | "
                    f"[2C OOD右臂] oodMAE={r2c['ood_rarm_mae_deg']:.2f}deg (vs orig={r2c['orig_rarm_mae_deg']:.2f}deg)",
                    flush=True,
                )
        finally:
            base16.close()

    # Suite 3: 官方 11 场景闭环视觉墙面按键 + 5 场景硬按钮干摩擦
    print("\n===== Suite 3: Official 11 Visual Wall Buttons + Hard-5 Stress =====", flush=True)
    # 排除 old_084000_stiff 节省约 1 分钟，或全部跑（全部跑也就 ~3 分钟，直接全部跑最完整！）
    suite3_11, suite3_hard5 = run_visual_buttons_suite(CANDIDATES)

    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "candidates": [
            {"name": n, "weights": str(p), "stiff_pd": s} for n, p, s in CANDIDATES
        ],
        "suite1_clean_48": suite1_clean,
        "suite2a_delay_friction_16": suite2a_delay_fric,
        "suite2b_push20n_unload_16": suite2b_push20n,
        "suite2c_ood_rarm_16": suite2c_ood_rarm,
        "suite3_visual_buttons_11": suite3_11,
        "suite3b_hard_buttons_5": suite3_hard5,
    }
    out_json = EVAL_DIR / "底座横评结果.json"
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] 全量评测完成，耗时 {out['elapsed_s']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
