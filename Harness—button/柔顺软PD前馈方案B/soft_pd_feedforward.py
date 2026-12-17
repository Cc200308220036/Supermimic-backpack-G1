"""方案 B（选项 B）：温和柔顺肩肘刚度 + 全软腕部 + 液压阻尼 + 三项前馈力矩补偿。

设计原则：
1. 站立/过渡期全右臂 7 轴严格与左臂训练软 PD 一致（14.251/0.907、16.778/1.068）；
   按压接管段仅将主承力肩肘 4 轴 kp 温和提升至 (32, 32, 24, 30)（不到原 70–80 的一半，
   既抑制 10–15 N 斜向顶键时的 Y/Z 弹性让位，又保持柔顺手感），腕部 3 轴全程锁死训练软 kp；
   同步按权重平滑补足液压粘滞阻尼 kd = (3.4, 3.2, 2.5, 3.2, 1.2, 1.3, 1.3)，抑制真机
   20–40 ms 延迟下的 1.2 Hz 欠阻尼晃动。
2. 不篡改位置目标 q_cmd（不在位置通道硬塞 20° 超前角），同时将外环 contact_correction 的
   Y/Z 闭环纠偏比例收柔至 0.55×（保留法向前向接触偏置与 1× 避杆上偏），兼顾稳态纠偏行程与无振荡。
3. 将三项补偿力矩全部合入电机前馈力矩通道 tau_ff（即 a483.py 中的 support_torque）：
   - 项 1：基于当前实测关节角 q 和实测骨盆旋转矩阵 R 的 100% 实时 7 轴重力前馈；
   - 项 2：基于平滑规划速度的全 7 轴速度阻尼前馈（抵消新增液压阻尼对正常抬手的拖曳，
          只抑制多余晃动）；
   - 项 3：仅在接近到位后（blend>=0.70、低速 <=0.35 rad/s）稳健累加的限幅力矩积分
          （ki=24/22/16/20，杜绝抬手期反向积分污染并在触键前吃平真机重力/摩擦静差，
          触键冻结、撤手 0.4 s 平滑淡出）。

可直接同时用于 MuJoCo 闭环仿真和真机 A483Trial（替换离线 50% 重力前馈与高刚度 PRESS_ARM_GAINS）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


def _smoothstep(x: float) -> float:
    t = float(np.clip(x, 0.0, 1.0))
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


@dataclass(frozen=True)
class SoftPDConfig:
    """方案 B 补偿器参数（默认值针对 Unitree G1 29-DOF 右臂 7 轴）。"""

    # 0. 按压接管段温和肩肘刚度 + 轻腕滚转微补强 + 液压粘滞阻尼 + 外环柔化 + 反力武装窗
    #    - press_arm_kp：肩肘 4 轴温和提至 (32, 32, 24, 30) 抵抗 10-15 N 斜向顶键偏斜；
    #      腕滚转 wr（25 Nm 电机）温和提至 20 抑制侧向甩偏；腕俯仰/偏航（4010 轻腕）为 None 锁死训练软 kp。
    #    - press_arm_kd：匹配温和刚度的液压阻尼，抑制真机 20-40 ms 延迟下的 1.2 Hz 晃动。
    #    - contact_correction_scale：外环 Y/Z 闭环纠偏比例（0.55x 保留 ±11 mm 纠偏行程且不诱发甩动）。
    #    - force_arm_gap_m：前推段反力收手距离武装窗（20 mm，容忍 ~1 cm 视觉深度误差，防 15+ N 漏触发）。
    press_arm_kp: tuple[float | None, ...] = (32.0, 32.0, 24.0, 30.0, 20.0, None, None)
    press_arm_kd: tuple[float, ...] = (3.4, 3.2, 2.5, 3.2, 1.3, 1.3, 1.3)
    contact_correction_scale: float = 0.55
    force_arm_gap_m: float = 0.020

    # 1. 实时 7 轴重力前馈：按 100% 补偿（真机前伸时实测重力仍略高于模型，余量由限幅积分补齐）
    gravity_scale: float = 1.0
    gravity_limit_nm: tuple[float, ...] = (10.0, 10.0, 10.0, 10.0, 4.0, 4.0, 4.0)

    # 2. 全 7 轴速度阻尼前馈：tau_v = velocity_scale * kd * dq_des_smooth
    #    使用慢推/正常规划轨迹速度并经一阶低通滤波，充分抵消新增液压阻尼在正常前推期的拖曳，
    #    让阻尼只抑制多余抖动；4010 轻腕上限严守 (0.35, 0.25, 0.25) 防冲限位。
    velocity_scale: float = 0.85
    velocity_lpf_alpha: float = 0.30
    velocity_limit_nm: tuple[float, ...] = (4.5, 4.2, 3.5, 4.2, 0.35, 0.25, 0.25)

    # 软限位方向保护门控：关节距软限位小于 start_deg 时，指向限位外侧的前馈平滑衰减到 zero_deg 归零
    soft_limit_guard_start_deg: float = 8.0
    soft_limit_guard_zero_deg: float = 2.0
    gravity_limit_guard_start_deg: float = 4.0
    gravity_limit_guard_zero_deg: float = 1.5
    # 给下发给右臂 7 轴的目标角预留软限位内边距（度），给软 PD 留出物理刹车缓冲空间
    arm_target_soft_margin_deg: float = 1.5

    # 3. 稳健低速限幅力矩积分（仅在抬手到位后开启，杜绝早段抬手攒入反向正积分；
    #    同时覆盖 sp 正常前推速率 0.5-0.65 rad/s，确保触键前提前吃平真机重力/摩擦静差）
    integral_gain_nm_per_rad_s: tuple[float, ...] = (
        24.0, 22.0, 16.0, 20.0, 6.0, 6.0, 6.0,
    )
    integral_limit_nm: tuple[float, ...] = (2.8, 2.0, 1.6, 1.4, 0.45, 0.45, 0.45)
    # 关节角速度低于此阈值时满额积分（覆盖 sp 正常前推 ~0.5-0.6 rad/s），超过 1.5 倍阈值平滑降为 0
    max_integral_speed_rad_s: float = 0.70
    # 自由空间门控：仅在真正贴近键面（<= 3 mm）或估算反力 >= 11 N（高于真机 5-6 N 悬空背景力、
    # 低于 15 N 收手阈值）时冻结积分，确保 7-15 mm 悬空阶段仍能把最后静差彻底吃平
    contact_freeze_gap_m: float = 0.003
    contact_freeze_force_n: float = 11.0
    # 触发收手或进入撤离段后，积分力矩平滑淡出时间（秒）
    integral_fade_out_s: float = 0.40
    # 仅在右臂接近完全接管（抬手末段及前推段）时开启积分，杜绝早段抬手攒入反向积分
    min_blend_for_integral: float = 0.70

    # 总前馈力矩额外安全封顶（实际还会再受 motor.torque_limit 约束）
    total_feedforward_margin_ratio: float = 0.85


class SoftPDFeedforward:
    """右臂软 PD 三项前馈力矩控制器（可复用于 MuJoCo 仿真与 G1 真机）。"""

    def __init__(
        self,
        kinematics_model,
        joint_names: list[str] | tuple[str, ...],
        arm_indices: list[int] | np.ndarray,
        dt: float,
        config: SoftPDConfig | None = None,
    ):
        import mujoco

        self._mujoco = mujoco
        self.model = kinematics_model
        self.data = mujoco.MjData(kinematics_model)
        self.joint_names = tuple(joint_names)
        self.arm_indices = np.asarray(arm_indices, dtype=int)
        if len(self.arm_indices) != 7:
            raise ValueError(f"右臂需要 7 个关节索引，当前收到 {len(self.arm_indices)}")
        self.dt = float(dt)
        self.config = config or SoftPDConfig()

        self._qpos_adr = np.array(
            [kinematics_model.joint(name).qposadr.item() for name in self.joint_names],
            dtype=int,
        )
        self._dof_adr = np.array(
            [kinematics_model.joint(name).dofadr.item() for name in self.joint_names],
            dtype=int,
        )
        self._arm_dofs = self._dof_adr[self.arm_indices]

        self._press_arm_kp = tuple(self.config.press_arm_kp)
        self._press_arm_kd = np.asarray(self.config.press_arm_kd, dtype=float)
        self._gravity_limit = np.asarray(self.config.gravity_limit_nm, dtype=float)
        self._velocity_limit = np.asarray(self.config.velocity_limit_nm, dtype=float)
        self._ki = np.asarray(self.config.integral_gain_nm_per_rad_s, dtype=float)
        self._integral_limit = np.asarray(self.config.integral_limit_nm, dtype=float)
        self._guard_start_rad = np.deg2rad(self.config.soft_limit_guard_start_deg)
        self._guard_zero_rad = np.deg2rad(self.config.soft_limit_guard_zero_deg)
        self._grav_guard_start_rad = np.deg2rad(self.config.gravity_limit_guard_start_deg)
        self._grav_guard_zero_rad = np.deg2rad(self.config.gravity_limit_guard_zero_deg)

        self.reset()

    @staticmethod
    def _apply_directional_guard(
        torque: np.ndarray,
        dist_lo: np.ndarray,
        dist_hi: np.ndarray,
        start_rad: float,
        zero_rad: float,
    ) -> np.ndarray:
        """靠近软限位时，只衰减指向限位外侧的力矩，拉回安全区内的力矩完全保留。"""
        span = max(start_rad - zero_rad, 1e-6)
        scale_neg = np.clip((dist_lo - zero_rad) / span, 0.0, 1.0)
        scale_pos = np.clip((dist_hi - zero_rad) / span, 0.0, 1.0)
        return np.where(torque < 0.0, torque * scale_neg, torque * scale_pos)

    def blended_arm_kp(self, standing_kp_arm: np.ndarray, blend: float) -> np.ndarray:
        """按右臂接管权重在站立训练软 kp 与按压温和 kp 之间平滑过渡（None 轴严格保持训练软 kp）。"""
        w = float(np.clip(blend, 0.0, 1.0))
        standing = np.asarray(standing_kp_arm, dtype=float)
        target = np.array(
            [standing[i] if v is None else float(v) for i, v in enumerate(self._press_arm_kp)],
            dtype=float,
        )
        return standing + w * (target - standing)

    def blended_arm_kd(self, standing_kd_arm: np.ndarray, blend: float) -> np.ndarray:
        """按右臂接管权重在站立训练 kd 与按压液压阻尼 kd 之间平滑过渡。"""
        w = float(np.clip(blend, 0.0, 1.0))
        standing = np.asarray(standing_kd_arm, dtype=float)
        return standing + w * (self._press_arm_kd - standing)

    def clamp_target_with_margin(
        self,
        q_target_arm: np.ndarray,
        lower_arm: np.ndarray,
        upper_arm: np.ndarray,
    ) -> np.ndarray:
        """为右臂目标角预留软限位内边距，避免规划角贴死软限位边界导致微小超调即停机。"""
        margin = np.deg2rad(self.config.arm_target_soft_margin_deg)
        low = np.asarray(lower_arm, dtype=float) + margin
        high = np.asarray(upper_arm, dtype=float) - margin
        valid = low < high
        low = np.where(valid, low, lower_arm)
        high = np.where(valid, high, upper_arm)
        return np.clip(np.asarray(q_target_arm, dtype=float), low, high)

    def reset(self) -> None:
        self.integral_nm = np.zeros(7, dtype=float)
        self.filtered_vel_rad_s = np.zeros(7, dtype=float)
        self.fade_elapsed_s: float | None = None
        self.frozen_for_contact = False
        self.last_components = {
            "gravity_nm": np.zeros(7, dtype=float),
            "velocity_nm": np.zeros(7, dtype=float),
            "integral_nm": np.zeros(7, dtype=float),
            "total_nm": np.zeros(7, dtype=float),
            "integral_active": False,
        }

    def gravity_torque_nm(self, q: np.ndarray, base_rotation: np.ndarray) -> np.ndarray:
        """按当前实测关节角 q 和实测骨盆旋转矩阵 base_rotation 实时计算 7 轴重力矩。"""
        m, d = self.model, self.data
        d.qpos[:3] = 0.0
        self._mujoco.mju_mat2Quat(d.qpos[3:7], np.asarray(base_rotation, dtype=float).ravel())
        d.qpos[self._qpos_adr] = q
        d.qvel[:] = 0.0
        self._mujoco.mj_forward(m, d)
        raw_gravity = self.config.gravity_scale * d.qfrc_bias[self._arm_dofs]
        return np.clip(raw_gravity, -self._gravity_limit, self._gravity_limit)

    def compute(
        self,
        *,
        q: np.ndarray,
        dq: np.ndarray,
        base_rotation: np.ndarray,
        q_target_arm: np.ndarray,
        prev_target_arm: np.ndarray,
        kd_arm: np.ndarray,
        arm_step_limit: float,
        blend: float,
        torque_limit_arm: np.ndarray,
        lower_arm: np.ndarray | None = None,
        upper_arm: np.ndarray | None = None,
        planned_vel_arm: np.ndarray | None = None,
        hand_gap_m: float | None = None,
        estimated_force_n: float | None = None,
        allow_integral: bool = True,
        returning: bool = False,
        withdrawing: bool = False,
    ) -> np.ndarray:
        """计算本拍右臂 7 轴前馈力矩（Nm），供直接写入 support_torque[arm_indices]。"""
        weight = float(np.clip(blend, 0.0, 1.0))
        if weight <= 0.0 and not returning:
            self.integral_nm[:] = 0.0
            self.filtered_vel_rad_s[:] = 0.0
            self.fade_elapsed_s = None
            self.frozen_for_contact = False
            zeros = np.zeros(7, dtype=float)
            self.last_components = {
                "gravity_nm": zeros.copy(),
                "velocity_nm": zeros.copy(),
                "integral_nm": zeros.copy(),
                "total_nm": zeros.copy(),
                "integral_active": False,
            }
            return zeros

        q_arm = np.asarray(q, dtype=float)[self.arm_indices]
        q_tgt = np.asarray(q_target_arm, dtype=float)
        q_prev = np.asarray(prev_target_arm, dtype=float)
        has_limits = lower_arm is not None and upper_arm is not None
        if has_limits:
            lo = np.asarray(lower_arm, dtype=float)
            hi = np.asarray(upper_arm, dtype=float)
            # 同时取实测角和目标角离软限位的较小余量，提前刹车
            dist_lo = np.minimum(q_arm - lo, q_tgt - lo)
            dist_hi = np.minimum(hi - q_arm, hi - q_tgt)

        # 项 1：实时 7 轴重力前馈（按接管权重平滑过渡；贴近软限位时衰减外推分量）
        tau_g = weight * self.gravity_torque_nm(q, base_rotation)
        if has_limits:
            tau_g = self._apply_directional_guard(
                tau_g, dist_lo, dist_hi, self._grav_guard_start_rad, self._grav_guard_zero_rad
            )

        # 项 2：全 7 轴速度阻尼前馈（使用平滑规划速度并做低通滤波；目标停住/反向或贴近限位立即清零防冲）
        actual_travel = np.clip(q_tgt - q_prev, -arm_step_limit, arm_step_limit)
        actual_vel = actual_travel / self.dt
        if planned_vel_arm is not None:
            raw_vel = np.asarray(planned_vel_arm, dtype=float).copy()
            stopped_neg = (actual_vel >= -1e-3) & (raw_vel < 0.0)
            stopped_pos = (actual_vel <= 1e-3) & (raw_vel > 0.0)
            raw_vel = np.where(stopped_neg | stopped_pos, 0.0, raw_vel)
        else:
            raw_vel = actual_vel
        max_vel = arm_step_limit / self.dt
        raw_vel = np.clip(raw_vel, -max_vel, max_vel)
        alpha = float(np.clip(self.config.velocity_lpf_alpha, 0.05, 1.0))
        self.filtered_vel_rad_s = (1.0 - alpha) * self.filtered_vel_rad_s + alpha * raw_vel
        # 目标已停住/顶限位时立刻消除低通滤波拖尾，防止刹不住冲出软限位
        self.filtered_vel_rad_s = np.where(
            (actual_vel >= -1e-3) & (self.filtered_vel_rad_s < 0.0), 0.0, self.filtered_vel_rad_s
        )
        self.filtered_vel_rad_s = np.where(
            (actual_vel <= 1e-3) & (self.filtered_vel_rad_s > 0.0), 0.0, self.filtered_vel_rad_s
        )
        tau_v = (weight * weight) * np.clip(
            self.config.velocity_scale * np.asarray(kd_arm, dtype=float) * self.filtered_vel_rad_s,
            -self._velocity_limit,
            self._velocity_limit,
        )
        if has_limits:
            tau_v = self._apply_directional_guard(
                tau_v, dist_lo, dist_hi, self._guard_start_rad, self._guard_zero_rad
            )

        # 项 3：低速限幅积分补偿（自由空间吃掉静差，触键冻结，撤手平滑淡出，靠近软限位不向外积分）
        should_fade = bool(returning or withdrawing)
        if should_fade and self.fade_elapsed_s is None:
            self.fade_elapsed_s = 0.0

        near_contact = (
            hand_gap_m is not None
            and np.isfinite(hand_gap_m)
            and hand_gap_m <= self.config.contact_freeze_gap_m
        )
        force_loaded = (
            estimated_force_n is not None
            and np.isfinite(estimated_force_n)
            and abs(estimated_force_n) >= self.config.contact_freeze_force_n
        )
        self.frozen_for_contact = bool(near_contact or force_loaded)

        integral_active = (
            bool(allow_integral)
            and not should_fade
            and self.fade_elapsed_s is None
            and not self.frozen_for_contact
            and weight >= self.config.min_blend_for_integral
        )
        if integral_active:
            dq_arm = np.abs(dq[self.arm_indices])
            v_lo = self.config.max_integral_speed_rad_s
            v_hi = 1.5 * v_lo
            speed_gate = np.clip((v_hi - dq_arm) / max(v_hi - v_lo, 1e-6), 0.0, 1.0)
            error_arm = q_tgt - q_arm
            delta_i = self._ki * self.dt * error_arm * speed_gate
            if has_limits:
                delta_i = self._apply_directional_guard(
                    delta_i, dist_lo, dist_hi, self._guard_start_rad, self._guard_zero_rad
                )
            self.integral_nm = np.clip(
                self.integral_nm + delta_i,
                -self._integral_limit,
                self._integral_limit,
            )

        if self.fade_elapsed_s is not None:
            self.fade_elapsed_s += self.dt
            fade_scale = 1.0 - _smoothstep(
                self.fade_elapsed_s / max(self.config.integral_fade_out_s, 1e-6)
            )
            tau_i = fade_scale * self.integral_nm
        else:
            tau_i = weight * self.integral_nm
        if has_limits:
            tau_i = self._apply_directional_guard(
                tau_i, dist_lo, dist_hi, self._guard_start_rad, self._guard_zero_rad
            )

        cap = self.config.total_feedforward_margin_ratio * np.asarray(torque_limit_arm, dtype=float)
        total = np.clip(tau_g + tau_v + tau_i, -cap, cap)

        self.last_components = {
            "gravity_nm": tau_g.copy(),
            "velocity_nm": tau_v.copy(),
            "integral_nm": tau_i.copy(),
            "total_nm": total.copy(),
            "integral_active": integral_active,
        }
        return total
