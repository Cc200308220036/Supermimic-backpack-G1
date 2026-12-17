"""50 Hz 下的连续奖励和阶段事件奖励。"""

import math
import torch
from .task_state import DEEP_BUTTON_Z_M, RETRACT_CLEARANCE_M, Stage


def return_reward(stage, previous_idle, idle, gap, stroke, entering_settle, completed):
    """距离单位为米。按位移计分，停在原处的距离进展为零。"""
    returning = stage >= Stage.RETRACT
    progress = 16.0 * (previous_idle - idle)
    distance_cost = 0.02 * (
        4.0 * idle
        + 3.0 * (RETRACT_CLEARANCE_M - gap).relu()
        + 2.0 * (stroke / 0.006).clamp(0, 1)
    )
    return (
        returning * (progress - distance_cost)
        + 4.0 * entering_settle
        + 20.0 * completed
    )


def placement_cost(old_peak, new_peak, current, first_wall, wall_gap):
    """位移峰值按新增量计费；贴墙与偏离足锚按持续时间计费。"""
    increase = (new_peak - 0.015).relu() - (old_peak - 0.015).relu()
    offset = ((current - 0.015) / 0.03).relu()
    near_wall = ((0.025 - wall_gap) / 0.025).clamp(0, 2)
    return (
        240 * increase
        + 8 * first_wall.float()
        + 0.02 * (6 * offset + 12 * near_wall.square())
    )


def support_cost(
    foot_step,
    foot_load,
    old_peak,
    new_peak,
    gap_before,
    gap_after,
    torso_up_before,
    torso_up,
):
    """按承重足的水平行程、足位新增峰值、双手腕距墙余量和躯干倾斜计分。"""
    travel = (foot_step - 0.00035).relu() * (foot_load / 35).clamp(0, 1)
    growth = (new_peak - 0.012).relu() - (old_peak - 0.012).relu()
    # 分别外推各几何体三个控制拍，约束墙板，给键帽的正常行程留出空间。
    predicted = gap_after - 3 * (gap_before - gap_after).relu()
    intrusion = ((0.035 - predicted.amin(1)) / 0.035).clamp(0, 2)
    excess = (torso_up.clamp(-1, 1).acos() - math.radians(22)).relu()
    previous_excess = (torso_up_before.clamp(-1, 1).acos() - math.radians(22)).relu()
    outward = (excess - previous_excess).relu()
    lean = excess / math.radians(13)
    return (
        140 * travel.amax(1)
        + 650 * growth
        + 70 * outward
        + 0.02 * (55 * intrusion.square() + 30 * lean.square())
    )


def calm_stand_cost(
    pelvis_delta,
    pelvis_vel_xy,
    pelvis_gyro,
    pelvis_rel_tilt,
    pelvis_yaw,
    torso_rel_tilt,
    q_lower,
    q_lower_start,
    dq_lower,
    residual,
    prev_residual,
    envelope,
    torso_yaw=None,
):
    """全程约束骨盆与躯干多余摆动，静止段加严，伸手按压段保留合理轻配合余量。"""
    active = envelope.clamp(0, 1)
    quiet = 1.0 - active
    w_quiet = 1.0 + 2.0 * quiet
    dx, dy = pelvis_delta[:, 0], pelvis_delta[:, 1]
    err_y = (dy.abs() - 0.015 * active).relu()
    err_x = (-dx - 0.015).relu() + (dx - (0.015 + 0.035 * active)).relu()
    pelvis_xy = w_quiet * (
        280.0 * err_y.square()
        + 10.0 * err_y
        + 180.0 * err_x.square()
        + 6.0 * err_x
    )
    pelvis_vel = w_quiet * (
        10.0 * pelvis_vel_xy.square().sum(1) + 2.0 * pelvis_gyro.square().sum(1)
    )
    err_pt = (
        pelvis_rel_tilt - (math.radians(2.0) + math.radians(2.0) * active)
    ).relu()
    pelvis_tilt = w_quiet * (75.0 * err_pt.square() + 5.0 * err_pt)
    yaw_neg = math.radians(2.0) + math.radians(1.5) * active
    yaw_pos = math.radians(2.5) + math.radians(14.0) * active
    err_py_neg = (-pelvis_yaw - yaw_neg).relu()
    err_py_pos = (pelvis_yaw - yaw_pos).relu()
    pelvis_yaw_cost = w_quiet * (
        140.0 * err_py_neg.square()
        + 12.0 * err_py_neg
        + 50.0 * err_py_pos.square()
        + 3.0 * err_py_pos
    )
    torso_yaw_cost = 0.0
    if torso_yaw is not None:
        ty_neg = math.radians(2.5) + math.radians(2.0) * active
        ty_pos = math.radians(3.0) + math.radians(22.0) * active
        err_ty_neg = (-torso_yaw - ty_neg).relu()
        err_ty_pos = (torso_yaw - ty_pos).relu()
        torso_yaw_cost = w_quiet * (
            120.0 * err_ty_neg.square()
            + 10.0 * err_ty_neg
            + 40.0 * err_ty_pos.square()
        )
    err_tt = (
        torso_rel_tilt - (math.radians(4.0) + math.radians(6.0) * active)
    ).relu()
    torso_tilt = w_quiet * (35.0 * err_tt.square() + 2.0 * err_tt)
    lower_vel = (
        0.5 * dq_lower[:, :12].square().sum(1)
        + 0.7 * dq_lower[:, 12:15].square().sum(1)
    )
    lower_err = (q_lower - q_lower_start).square()
    knee_bend = (q_lower[:, [3, 9]] - q_lower_start[:, [3, 9]]).relu().square().sum(1)
    lower_pose = (
        (1.2 + 2.8 * quiet) * lower_err[:, :12].sum(1)
        + 6.0 * knee_bend
        + 3.0 * quiet * lower_err[:, 12:15].sum(1)
    )
    residual_cost = (
        (0.025 + 0.06 * quiet) * residual.square().sum(1)
        + 0.08 * (residual - prev_residual).square().sum(1)
    )
    return 0.02 * (
        pelvis_xy
        + pelvis_vel
        + pelvis_tilt
        + pelvis_yaw_cost
        + torso_yaw_cost
        + torso_tilt
        + lower_vel
        + lower_pose
        + residual_cost
    )


def calm_stand_bonus(
    pelvis_delta,
    pelvis_vel_xy,
    pelvis_gyro,
    pelvis_rel_tilt,
    pelvis_yaw,
    torso_rel_tilt,
    residual,
    stage,
    envelope,
    torso_yaw=None,
    q_lower=None,
    q_lower_start=None,
):
    """有界高斯正向稳姿奖励：在保持总回报为正的前提下，引导策略向零横摆、正朝向、直膝与小残差收敛。"""
    active = envelope.clamp(0, 1)
    dx, dy = pelvis_delta[:, 0], pelvis_delta[:, 1]
    x_err = (-dx).relu() + (dx - 0.030 * active).relu()
    yaw_err = (-pelvis_yaw).relu() + (pelvis_yaw - math.radians(12.0) * active).relu()
    rate = torch.where(stage == Stage.PUSH, 0.8, 1.0)
    bonus = (
        2.2 * (-(dy / 0.022).square()).exp()
        + 1.0 * (-(x_err / 0.028).square()).exp()
        + 1.6 * (-(pelvis_rel_tilt / math.radians(3.5)).square()).exp()
        + 1.8 * (-(yaw_err / math.radians(5.0)).square()).exp()
        + 0.8 * (-(torso_rel_tilt / math.radians(8.0)).square()).exp()
        + 0.8 * (-(pelvis_vel_xy.square().sum(1) / 0.08**2)).exp()
        + 0.6 * (-(pelvis_gyro.square().sum(1) / 0.35**2)).exp()
        + 0.8 * (-(residual.square().sum(1) / 9.0)).exp()
    )
    if torso_yaw is not None:
        ty_err = (-torso_yaw).relu() + (
            torso_yaw - math.radians(20.0) * active
        ).relu()
        bonus = bonus + 1.4 * (-(ty_err / math.radians(6.0)).square()).exp()
    if q_lower is not None and q_lower_start is not None:
        knee_excess = (q_lower[:, [3, 9]] - q_lower_start[:, [3, 9]]).relu()
        bonus = bonus + 1.0 * (
            -(knee_excess.square().sum(1) / math.radians(8.0) ** 2)
        ).exp()
    return 0.02 * rate * bonus


def ref_anchor_reward(
    pelvis_delta,
    pelvis_vel_xy,
    pelvis_gyro,
    pelvis_rel_tilt,
    pelvis_yaw,
    ref_pelvis_yaw,
    q_all,
    ref_pose,
    dq_all,
    prev_dq,
    residual,
    prev_residual,
    stage,
    envelope,
    target_offset=None,
    extra_x=None,
    approach_overtime=None,
):
    """动态参考锚点模式下的稳姿、自然体态与平滑度综合奖励（净值 = 正向高斯奖 - 平滑护栏代价）。"""
    active = envelope.clamp(0, 1)
    quiet = 1.0 - active
    w_quiet = 1.0 + 2.0 * quiet
    dx, dy = pelvis_delta[:, 0], pelvis_delta[:, 1]
    yaw_diff = pelvis_yaw - ref_pelvis_yaw
    yaw_diff = torch.atan2(yaw_diff.sin(), yaw_diff.cos())
    offset = torch.zeros_like(dx) if target_offset is None else target_offset.clamp_min(0.0)
    reach_x = torch.zeros_like(dx) if extra_x is None else extra_x.clamp_min(0.0)
    overtime = (
        torch.zeros_like(dx, dtype=torch.bool)
        if approach_overtime is None
        else approach_overtime
    )
    pose_relax = 1.0 / (1.0 + 5.0 * active * offset)

    leg_err = (q_all[:, :12] - ref_pose[:, :12]).square()
    waist_err = (q_all[:, 12:15] - ref_pose[:, 12:15]).square()
    arm_err = (q_all[:, 15:29] - ref_pose[:, 15:29]).square()
    knee_excess = (q_all[:, [3, 9]] - ref_pose[:, [3, 9]]).relu()

    # 有界高斯正向奖励：标定键位附近严格贴合参考体态，远端极角按偏离度放松躯干约束，接近超时段清零以杜绝拖延。
    rate = torch.where(overtime, 0.0, torch.where(stage == Stage.PUSH, 0.85, 1.0))
    bonus = (
        1.8 * (-(dy / 0.025).square()).exp()
        + 1.6 * (-(yaw_diff / math.radians(6.0)).square()).exp()
        + pose_relax
        * (
            1.2 * (-(pelvis_rel_tilt / math.radians(4.5)).square()).exp()
            + 1.6 * (-(leg_err.mean(1) / math.radians(8.0) ** 2)).exp()
            + 1.6 * (-(waist_err.mean(1) / math.radians(6.0) ** 2)).exp()
        )
        + 1.0 * (-(arm_err.mean(1) / math.radians(15.0) ** 2)).exp()
        + 1.2 * (-(residual.square().sum(1) / 4.0)).exp()
    )

    err_y = (dy.abs() - (0.015 + 0.12 * offset) * active).relu()
    err_x = (-dx - 0.015).relu() + (
        dx - (0.015 + (0.040 + 0.55 * reach_x) * active)
    ).relu()
    pelvis_xy = w_quiet * (
        200.0 * err_y.square()
        + 8.0 * err_y
        + 150.0 * err_x.square()
        + 5.0 * err_x
    )
    pelvis_vel = w_quiet * (
        10.0 * pelvis_vel_xy.square().sum(1) + 2.0 * pelvis_gyro.square().sum(1)
    )
    err_yaw = (
        yaw_diff.abs()
        - (math.radians(2.5) + (math.radians(6.0) + 0.35 * offset) * active)
    ).relu()
    pelvis_yaw_cost = w_quiet * (80.0 * err_yaw.square() + 6.0 * err_yaw)
    err_pt = (
        pelvis_rel_tilt
        - (math.radians(2.5) + (math.radians(3.0) + 0.35 * offset) * active)
    ).relu()
    pelvis_tilt = w_quiet * pose_relax * (60.0 * err_pt.square() + 4.0 * err_pt)
    pose_cost = (
        4.0 * (0.5 + 0.5 * pose_relax) * leg_err.sum(1)
        + 12.0 * knee_excess.square().sum(1)
        + 6.0 * pose_relax * waist_err.sum(1)
    )
    jerk_cost = (
        0.35 * (dq_all - prev_dq).square().sum(1)
        + (0.04 + 0.08 * quiet) * residual.square().sum(1)
        + 0.15 * (residual - prev_residual).square().sum(1)
    )
    cost = (
        pelvis_xy
        + pelvis_vel
        + pelvis_yaw_cost
        + pelvis_tilt
        + pose_cost
        + jerk_cost
        + 3.0 * overtime.float()
    )
    return 0.02 * (rate * bonus - cost)


def height_reward(
    height,
    stage,
    gap,
    lateral,
    inward_step,
    pre_progress,
    foot_step,
    support,
    peak_growth,
    first_wall,
):
    """手与脚的位移均为一个控制周期内的实测米数。"""
    # 向键面前进时预留两个控制周期减速。对准后允许正常压入键帽。
    off_center = ((lateral - 0.015) / 0.030).clamp(0, 1)
    clearance = -0.012 + 0.047 * off_center
    predicted_gap = gap - 2 * inward_step.relu()
    intrusion = ((clearance - predicted_gap) / 0.03).clamp(0, 2)
    high_cost = 32 * first_wall.float() + 0.02 * 24 * intrusion.square()

    # 低位接近同时计入手的进展和支撑脚的水平运动，峰值覆盖脚抬起的情形。
    loaded_travel = ((foot_step - 0.0006).relu() * support).amax(1)
    low_reward = (
        18 * pre_progress * (stage == Stage.APPROACH)
        - 100 * loaded_travel
        - 260 * peak_growth
    )
    return (height < DEEP_BUTTON_Z_M) * low_reward - (height > 0.30) * high_cost


def reward(
    env,
    stage,
    pre,
    gap,
    lateral,
    previous_idle,
    idle,
    hand_speed,
    foot_vel,
    foot_yaw,
    forces,
    tilt,
    torque,
    residual,
    raw_delta,
    trigger,
    completed,
    failed,
):
    s, d, limits = env.scene, env.scene.data, env.limits
    q = d.qpos[:, s.pos]
    dq = d.qvel[:, s.vel]
    qerr = q - env.stand_joints
    stroke = d.qpos[:, s.slide]
    speed = d.qvel[:, :2].norm(dim=1)
    approach = (
        2 * ((-pre.square() / 0.15**2).exp() + 0.5 * (-pre.square() / 0.04**2).exp())
        - 8 * (0.065 - gap).relu()
    )
    push = 2.5 * (-(lateral / 0.03).square() - ((gap + 0.015) / 0.05).square()).exp()
    push += (
        4 * (stroke / 0.008).clamp(0, 1.2) * (forces[:, 0] > 0.5)
        - 2 * (hand_speed - 0.45).relu().square()
    )
    # 站稳期间仍引导手臂归位，并奖励连续满足整体验收条件的拍数。
    settle = (
        4.0 * (-(idle / 0.10).square()).exp()
        + 4.0 * (env.task.hold / 30).clamp(max=1)
        - 2.5 * qerr.square().mean(1)
        - 4.0 * (speed - 0.08).relu()
    )
    dense = torch.where(
        stage == Stage.APPROACH,
        approach,
        torch.where(
            stage == Stage.PUSH,
            push,
            torch.where(stage == Stage.RETRACT, 0.0, settle),
        ),
    )
    feet = d.site_xpos[:, env.feet]
    dense -= 12 * (
        (feet[:, :, :2] - env.foot_start[:, :, :2]).square().sum((1, 2))
        + 0.05 * foot_yaw.square().sum(1)
    )
    dense -= 4 * (
        foot_vel[:, :, :2].square().sum((1, 2))
        + (feet[:, :, 2] - 0.015).relu().square().sum(1)
    )
    dense -= 0.15 * qerr[:, 15:22].square().sum(1)
    dense -= (
        0.05 * (residual - env.prev_u).square().sum(1)
        + 0.10 * raw_delta.square().sum(1)
        + 0.005 * residual.square().sum(1)
    )
    if env.reference_pose is None:
        low = env.goal_local[:, 2] < -0.15
        margin = torch.where(
            low,
            math.radians(limits["low_tilt_margin_deg"]),
            math.radians(limits["tilt_margin_deg"]),
        )
        dense -= (
            6 * (tilt - margin).relu().square()
            + 12 * low * (tilt - math.radians(12)).relu().square()
        )
    dense -= 0.05 * (
        torque.abs() - limits["torque_fraction"] * env.torque_limit
    ).relu().square().sum(1)
    dense -= 2.5 * (
        (env.soft[:, 0] + limits["joint_position_margin"] - q).relu()
        + (q - env.soft[:, 1] + limits["joint_position_margin"]).relu()
    ).sum(1)
    dense -= 0.2 * (dq.abs() - limits["joint_speed_margin"]).relu().square().sum(1)
    dense -= 0.5 * (d.qvel[:, 3:6].norm(dim=1) - limits["gyro_margin"]).relu().square()
    dense -= 0.15 * forces[:, 1].clamp(max=50) * (forces[:, 1] > 1)
    entering_settle = (
        (stage == Stage.RETRACT) & (env.task.stage == Stage.SETTLE) & ~failed
    )
    recovery = return_reward(
        stage, previous_idle, idle, gap, stroke, entering_settle, completed
    )
    return (
        0.02 * dense + recovery + 15 * (trigger & ~failed).float() - 10 * failed.float()
    )
