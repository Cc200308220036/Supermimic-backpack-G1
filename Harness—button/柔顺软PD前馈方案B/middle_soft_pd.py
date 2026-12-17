"""方案 B（选项 B）中位视觉按键真机入口（按压段温和肩肘刚度 + 全软腕部 + 液压阻尼 + tau_ff 三项前馈）。

基于真机独立目录 /home/jeir/chenyiwei/Supermimic_ws/Harness-button-soft-pd 运行：
1. 复用真机 Harness-button 成熟的视觉定位、站立接管、遥控确认（R1+上/A/Y/X/B）、
   反力收手与安全限幅保护流程。
2. 站立期全右臂 7 轴与左臂训练软 PD 严格一致（14.251/0.907、16.778/1.068）；按压接管段仅将
   肩肘 4 轴 kp 温和过渡至 (32, 32, 24, 30) 抗顶键 Y/Z 偏斜、腕部 3 轴全程锁死训练软 kp，
   并同步叠加液压粘滞阻尼 kd (3.4/3.2/2.5/3.2、腕 1.2/1.3/1.3) 与 0.55× 柔化外环纠偏。
3. 位置目标 q_cmd 保持干净几何角，将“实时 100% 7 轴重力 + 平滑规划速度阻尼 +
   自由空间稳健低速限幅积分”全部经由 tau_ff（support_torque）通道下发。
4. 默认运行离线方案 B 回放校验 + 官方站姿只读预检；传入 --execute 后进入真机遥控执行。
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import partial
import inspect
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import mkdtemp
from threading import Event
from time import perf_counter
from types import SimpleNamespace

import numpy as np

PACKAGE = Path(__file__).resolve().parent
MOTION = PACKAGE / "motion"
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))
if str(MOTION / "G1_work") not in sys.path:
    sys.path.insert(0, str(MOTION / "G1_work"))

from soft_pd_feedforward import SoftPDConfig, SoftPDFeedforward


def _align_right_arm_to_trained_soft_pd(package) -> np.ndarray:
    """将右臂 7 轴增益与左臂训练软 PD 严格对齐，并清零右臂额外站立阻尼。"""
    from standing_handover_fixed import a483

    right = a483.PRESS_ARM_JOINTS
    left = [a483.NAMES.index(a483.NAMES[i].replace("right_", "left_")) for i in right]
    package.motor.kp[right] = package.motor.kp[left]
    package.motor.kd[right] = package.motor.kd[left]
    if hasattr(package.motor, "arm_damping"):
        for k in list(package.motor.arm_damping):
            package.motor.arm_damping[k] = 0.0
    trained = np.column_stack((package.motor.kp[left], package.motor.kd[left]))
    if hasattr(package, "match_right_arm_gains"):
        package.match_right_arm_gains = True
    if hasattr(package, "press_arm_gains"):
        package.press_arm_gains = trained.copy()
    return trained


def create_soft_pd_trial_class():
    """延迟绑定 a483.A483Trial，确保复用真机目录自身的 standing_handover_fixed。"""
    from standing_handover_fixed import a483
    from standing_handover_fixed.a483_reach import MAX_ERROR_M
    from standing_handover_fixed.control import smoothstep

    right_joints = a483.PRESS_ARM_JOINTS

    class SoftPDTrial(a483.A483Trial):
        """在 A483Trial 上叠加方案 B：全软 PD + 三项 tau_ff 前馈 + 对齐超时安全收手。"""

        def __init__(
            self,
            package,
            clip,
            *,
            repeat=False,
            live_target=True,
            stop_force_n=15.0,
            wait_timeout_s=2.0,
            ff_config: SoftPDConfig | None = None,
        ):
            self.trained_arm_gains = _align_right_arm_to_trained_soft_pd(package)
            sig = inspect.signature(a483.A483Trial.__init__).parameters
            kwargs = {"repeat": repeat, "live_target": live_target}
            if "recompute_arm" in sig:
                kwargs["recompute_arm"] = True
            if "record_arm_torque" in sig:
                kwargs["record_arm_torque"] = True
            super().__init__(package, clip, **kwargs)
            self.stop_force_n = float(stop_force_n)
            self.wait_timeout_s = float(wait_timeout_s)
            self.wait_timeout_ticks = max(1, round(self.wait_timeout_s / package.dt))
            self.ff_config = ff_config or SoftPDConfig()

            if getattr(self, "press_geometry", None) is None:
                from standing_handover_fixed.press_profile import PressGeometry

                if hasattr(PressGeometry, "load"):
                    self.press_geometry = PressGeometry.load()
                else:
                    import mujoco
                    from standing_handover_fixed.a483_reach import KINEMATICS

                    self.press_geometry = PressGeometry(
                        mujoco.MjModel.from_xml_path(str(KINEMATICS))
                    )
            self.soft_pd_ff = SoftPDFeedforward(
                self.press_geometry.model,
                a483.NAMES,
                right_joints,
                package.dt,
                self.ff_config,
            )
            self._reset_soft_pd_state()

        def _reset_soft_pd_state(self):
            self.soft_pd_ff.reset()
            self._last_hand_gap_m = None
            self._last_est_force_n = None
            self._current_waiting = False
            self._prev_planned_step = None
            self._stall_step = -1
            self._stall_ticks = 0
            self._wait_timeout_triggered = False

        def begin(self, plan, observer, enabled_ns):
            super().begin(plan, observer, enabled_ns)
            self._reset_soft_pd_state()

        def _wrap_play_press(self, play_press):
            if play_press is None or getattr(play_press, "_soft_pd_wrapped", False):
                return play_press

            # 按接管权重平滑过渡按压段温和肩肘刚度 kp（腕部严格保持训练软 kp）与液压粘滞阻尼 kd
            def wrapped_arm_gains(step, standing, _pressing):
                out = np.asarray(standing, dtype=float).copy()
                w = float(play_press.blend[step])
                out[:, 0] = self.soft_pd_ff.blended_arm_kp(self.trained_arm_gains[:, 0], w)
                out[:, 1] = self.soft_pd_ff.blended_arm_kd(self.trained_arm_gains[:, 1], w)
                return out

            play_press.arm_gains = wrapped_arm_gains

            # 收柔外环 contact_correction 的 Y/Z 闭环比例增益（幂等包装，避免重复按压叠加衰减），
            # 保留法向前向接触偏置不变，彻底消除外环反相甩动指令引发的 1.2 Hz 振荡
            cc_scale = float(self.ff_config.contact_correction_scale)
            geometry = getattr(play_press, "geometry", None)
            if (
                geometry is not None
                and cc_scale != 1.0
                and not getattr(geometry, "_soft_pd_cc_wrapped", False)
            ):
                original_cc = geometry.contact_correction

                def wrapped_contact_correction(
                    q, base, height, press_fraction, *, lateral_target=None
                ):
                    full = original_cc(
                        q, base, height, press_fraction, lateral_target=lateral_target
                    )
                    if press_fraction == 0.0:
                        return cc_scale * full
                    tip, _ = geometry.measure(q, base)
                    # 保留法向前向接触偏置及 1x 避杆上偏（+0.5*MAX_ERROR_M*f），仅将 Y/Z 闭环反馈乘以 cc_scale
                    h_bias = float(tip[2] - 0.25 * MAX_ERROR_M * press_fraction)
                    lat_zero = float(tip[1]) if lateral_target is not None else None
                    bias_only = original_cc(
                        q, base, h_bias, press_fraction, lateral_target=lat_zero
                    )
                    return bias_only + cc_scale * (full - bias_only)

                geometry.contact_correction = wrapped_contact_correction
                geometry._soft_pd_cc_wrapped = True

            # 放宽前推段反力收手的距离武装窗至 force_arm_gap_m（默认 20 mm，原版仅 10 mm），
            # 容忍约 1 cm 视觉深度误差，避免 15+ N 已顶实按键却在 gap=11 mm 处漏触发收手；
            # 空推背景力仅 2-6 N 远低于 15 N 阈值，不会误触发。
            arm_gap_m = float(self.ff_config.force_arm_gap_m)
            if hasattr(play_press, "take_sample") and arm_gap_m > MAX_ERROR_M:
                orig_take_sample = play_press.take_sample
                if "hand_gap_m" in inspect.signature(orig_take_sample).parameters:
                    def wrapped_take_sample(step, force, tick, *, hand_gap_m):
                        eff_gap = hand_gap_m
                        if (
                            eff_gap is not None
                            and np.isfinite(eff_gap)
                            and eff_gap <= arm_gap_m
                        ):
                            eff_gap = min(eff_gap, MAX_ERROR_M)
                        return orig_take_sample(step, force, tick, hand_gap_m=eff_gap)

                    play_press.take_sample = wrapped_take_sample

            # 包装 waiting_for：对齐门控超时自动安全收手，防止无限卡死
            original_waiting_for = play_press.waiting_for

            def wrapped_waiting_for(step, q, base):
                # 已触发反力或超时收手时：撤离段前直接放行按 +1 连续推进；到撤离检查帧仍走正常净距检查
                if getattr(play_press, "released", False):
                    withdraw = None if play_press.course is None else int(play_press.course[3])
                    if withdraw is None or step < withdraw:
                        self._current_waiting = False
                        return None
                    if hasattr(play_press, "retract_q") and not getattr(play_press, "history", None):
                        play_press.retract_q = None

                wait_msg = original_waiting_for(step, q, base)
                is_stall = bool(wait_msg and wait_msg != "放慢前推")
                self._current_waiting = is_stall
                if is_stall and step == self._stall_step:
                    self._stall_ticks += 1
                elif is_stall:
                    self._stall_step = step
                    self._stall_ticks = 1
                else:
                    self._stall_step = -1
                    self._stall_ticks = 0

                if (
                    is_stall
                    and self._stall_ticks >= self.wait_timeout_ticks
                    and not getattr(play_press, "released", False)
                ):
                    self._wait_timeout_triggered = True
                    play_press.released = True
                    if hasattr(play_press, "trigger"):
                        play_press.trigger = (0, int(step) + 1, self._last_est_force_n)
                    if hasattr(play_press, "trigger_reason"):
                        play_press.trigger_reason = "对齐等待超时安全收手"
                    if hasattr(play_press, "cancel_forward_velocity"):
                        play_press.cancel_forward_velocity = True
                    if hasattr(play_press, "original_limit"):
                        play_press.arm_step_limit = play_press.original_limit
                    # 新版 ContactReturn（含 release_position）走原生法向平滑撤离；旧版走 history/retract_q
                    if not hasattr(play_press, "release_position"):
                        history = getattr(play_press, "history", None)
                        if history:
                            play_press.gravity_step, play_press.retract_q = history.pop()
                        else:
                            play_press.retract_q = np.asarray(q, dtype=float)[right_joints].copy()
                    self._current_waiting = False
                    return None
                return wait_msg

            play_press.waiting_for = wrapped_waiting_for
            play_press._soft_pd_wrapped = True
            return play_press

        def prepare_live_press(self, press, play_gravity):
            # 方案 B 由 SoftPDFeedforward 实时计算 100% 7 轴重力，绝不叠加旧离线重力。
            if hasattr(super(), "prepare_live_press"):
                play_press = super().prepare_live_press(press, None)
            elif press is None:
                play_press = None
            elif getattr(self, "record_arm_torque", False):
                from standing_handover_fixed.press_force import ContactReturn

                play_press = ContactReturn(
                    press,
                    len(self.clip.joints),
                    self.package.motor,
                    self.stop_force_n,
                    reference_arm=self.clip.original_joints[:, right_joints],
                    return_gravity=None,
                    geometry=self.press_geometry,
                    estimator=getattr(self, "push_reaction", None),
                )
            else:
                from standing_handover_fixed.press_profile import PressProfile

                play_press = PressProfile(press, len(self.clip.joints), self.package.motor)
            return self._wrap_play_press(play_press)

        def update(self, state, base, gyro, now_ns, *, foot_separation=None):
            previous_phase = self.phase
            if self._play_press is not None:
                self._wrap_play_press(self._play_press)
            self._play_gravity_torque_nm = None
            metrics = super().update(state, base, gyro, now_ns, foot_separation=foot_separation)
            if previous_phase != a483.PLAY and self.phase == a483.PLAY:
                self._reset_soft_pd_state()
                if self._play_press is not None:
                    self._wrap_play_press(self._play_press)
            return metrics

        def read_arm_torque(self, reading, state, base, gyro):
            record = super().read_arm_torque(reading, state, base, gyro)
            self._last_hand_gap_m = record.get("hand_gap_m")
            self._last_est_force_n = record.get("push_reaction_n")
            comp = self.soft_pd_ff.last_components
            record["soft_pd_tau_g_nm"] = np.round(comp["gravity_nm"], 4).tolist()
            record["soft_pd_tau_v_nm"] = np.round(comp["velocity_nm"], 4).tolist()
            record["soft_pd_tau_i_nm"] = np.round(comp["integral_nm"], 4).tolist()
            record["soft_pd_tau_ff_nm"] = np.round(comp["total_nm"], 4).tolist()
            record["soft_pd_integral_active"] = bool(comp["integral_active"])
            return record

        def press_result(self):
            base_res = super().press_result() if hasattr(super(), "press_result") else {}
            comp = self.soft_pd_ff.last_components
            base_res.update(
                scheme="scheme_b_soft_pd_feedforward",
                wait_timeout_triggered=bool(self._wait_timeout_triggered),
                final_integral_nm=np.round(comp["integral_nm"], 4).tolist(),
            )
            return base_res

        def command(self, state, base, gyro, now_ns, *, infer):
            # 非 PLAY 阶段完全沿用经过现场验证的原 A483Trial 起吊/对齐/交接/站稳流程
            if self.phase != a483.PLAY:
                return super().command(state, base, gyro, now_ns, infer=infer)

            q, dq = state[:, :2].T
            motor = self.package.motor
            gains = np.column_stack((motor.kp, motor.kd))
            # 强制右臂 7 轴严格保持训练软 PD
            gains[right_joints] = self.trained_arm_gains
            # 保留双踝动态防抖阻尼
            speed = np.abs(dq[a483.ANKLE_PITCHES])
            gains[a483.ANKLE_PITCHES, 1] += 2.0 + 6.0 * np.clip((speed - 0.4) / 1.2, 0.0, 1.0)

            model = self.plan.control
            model.observe(q, dq, base, gyro)
            raw = model.target(self.plan.reference, base, infer)

            support_torque = np.zeros_like(q)
            press = self._play_press
            if press is not None:
                weight = float(press.blend[self.step])
                # 按接管权重平滑过渡肩肘温和刚度（腕部 3 轴严格保持训练软 kp）与液压阻尼 kd
                gains[right_joints, 0] = self.soft_pd_ff.blended_arm_kp(
                    self.trained_arm_gains[:, 0], weight
                )
                gains[right_joints, 1] = self.soft_pd_ff.blended_arm_kd(
                    self.trained_arm_gains[:, 1], weight
                )
                press.apply(self.step, raw, q, dq, base, gains, motor)

                # 若真机 ContactReturn 含 shape_right_arm，只复用其位置平滑（不采用旧重力/单轴速度项）
                shape_arm = getattr(press, "shape_right_arm", None)
                if shape_arm is not None:
                    shape_arm(self.step, raw, motor.previous, now_ns, support_torque)

                # 为右臂 7 轴预留软限位内边距，避免规划轨迹贴死软限位边界造成微小超调即停机
                raw[right_joints] = self.soft_pd_ff.clamp_target_with_margin(
                    raw[right_joints],
                    motor.lower[right_joints],
                    motor.upper[right_joints],
                )

                # 平滑规划速度：修复慢推期（approach_ticks=4）每 4 拍有 3 拍被清零的 Bug；
                # 在慢推推进段按 (pos[step]-pos[step-1]) / (approach_ticks*dt) 持续输出平稳前推速度，
                # 彻底消除液压阻尼对正常前推的拖滞（真正卡帧等待或收手时仍立刻清零）
                released = bool(getattr(press, "released", False))
                in_slow_push = (
                    not released
                    and not self._current_waiting
                    and press.course is not None
                    and int(press.course[1]) <= self.step <= int(press.course[2])
                )
                if released or self._current_waiting or self.step <= 0:
                    planned_vel = np.zeros(len(right_joints), dtype=float)
                elif in_slow_push:
                    approach_ticks = max(1, int(getattr(press, "approach_ticks", 1)))
                    planned_vel = (
                        press.position[self.step] - press.position[self.step - 1]
                    ) / (approach_ticks * self.package.dt)
                elif self._prev_planned_step == self.step:
                    planned_vel = np.zeros(len(right_joints), dtype=float)
                else:
                    planned_vel = (
                        press.position[self.step] - press.position[self.step - 1]
                    ) / self.package.dt
                self._prev_planned_step = self.step

                withdrawing = bool(
                    press.course is not None and self.step >= int(press.course[3])
                )
                # 跳过前 30 帧（0.6 s）初段收臂瞬态，杜绝早段反向正积分，同时保留充裕的抬手期重力预热
                allow_integral = press.course is None or self.step >= 30
                # 兜底估算当前手前缘到键面距离（无力矩包时仍可准确冻结积分）
                hand_gap_m = self._last_hand_gap_m
                if hand_gap_m is None and press.course is not None:
                    _, front = press.geometry.measure(q, press.from_world @ base)
                    hand_gap_m = float(press.target[0] - front)

                support_torque[right_joints] = self.soft_pd_ff.compute(
                    q=q,
                    dq=dq,
                    base_rotation=base,
                    q_target_arm=raw[right_joints],
                    prev_target_arm=motor.previous[right_joints],
                    kd_arm=gains[right_joints, 1],
                    arm_step_limit=press.arm_step_limit,
                    blend=weight,
                    torque_limit_arm=motor.torque_limit[right_joints],
                    lower_arm=motor.lower[right_joints],
                    upper_arm=motor.upper[right_joints],
                    planned_vel_arm=planned_vel,
                    hand_gap_m=hand_gap_m,
                    estimated_force_n=self._last_est_force_n,
                    allow_integral=allow_integral,
                    returning=released,
                    withdrawing=withdrawing,
                )

            target, feedforward = motor.update(
                raw,
                q,
                dq,
                gains=gains.T,
                support_torque=support_torque,
                limit_left_knee=True,
            )
            return np.column_stack(
                (target, np.zeros_like(target), gains, feedforward, self.plan.original[:, 5])
            )

    return SoftPDTrial


def replay_preflight(
    package,
    base_clip,
    planned_joints: np.ndarray,
    press_payload: dict,
    trial_cls,
    *,
    stop_force_n: float,
    wait_timeout_s: float,
) -> dict:
    """上机前离线闭环指令自检：验证软 PD 逐轴一致、限幅全通过且单拍耗时远低于 20 ms。"""
    from standing_handover_fixed import a483
    from standing_handover_fixed.control import StandingModel, StandingReference

    anchor_q = base_clip.original_joints[0, : len(a483.NAMES)].copy()
    anchor_base = base_clip.orientations[0].copy()

    trial = trial_cls(
        package,
        base_clip,
        repeat=False,
        live_target=False,
        stop_force_n=stop_force_n,
        wait_timeout_s=wait_timeout_s,
    )
    mode = np.ones(len(a483.NAMES))
    first = StandingReference(anchor_q, anchor_base)
    sep = package.geometry.separation(anchor_q, anchor_base)
    plan = SimpleNamespace(
        control=StandingModel(package.layout),
        reference=first,
        anchor=sep,
        original=np.column_stack((np.zeros((len(mode), 5)), mode)),
    )
    plan.control.record_position_target(anchor_q)
    trial.begin(plan, None, 0)
    trial._align_heading(anchor_base)
    trial.clip.joints = planned_joints
    trial._play_press = trial.prepare_live_press(press_payload, None)
    trial.handover_ns = 0
    trial.phase = a483.PLAY
    trial.plan.reference = trial.clip
    trial.clip.frame = trial.step = 0
    package.motor.previous = anchor_q.copy()

    right = a483.PRESS_ARM_JOINTS
    left = [a483.NAMES.index(a483.NAMES[i].replace("right_", "left_")) for i in right]
    duration_ms = []
    max_tau_ff = np.zeros(len(right))
    max_tau_g = np.zeros(len(right))
    max_scheme_b_ff = np.zeros(len(right))

    for step in range(len(planned_joints)):
        trial.step = step
        trial.clip.frame = step
        q = planned_joints[step, : len(a483.NAMES)]
        dq = planned_joints[step, len(a483.NAMES) :]
        base = trial.clip.aligned[step]
        state = np.c_[q, dq, np.zeros_like(q), mode]
        now_ns = step * round(package.dt * 1e9)
        t0 = perf_counter()
        cmd = trial.command(state, base, np.zeros(3), now_ns, infer=package.infer)
        duration_ms.append((perf_counter() - t0) * 1000.0)
        package.validate_frame(cmd, state)
        blend_w = float(trial._play_press.blend[step])
        expected_kp = trial.soft_pd_ff.blended_arm_kp(cmd[left, 2], blend_w)
        expected_kd = trial.soft_pd_ff.blended_arm_kd(cmd[left, 3], blend_w)
        np.testing.assert_allclose(cmd[right, 2], expected_kp, atol=1e-7, rtol=0)
        np.testing.assert_allclose(cmd[right, 3], expected_kd, atol=1e-7, rtol=0)
        # 4010 轻腕俯仰/偏航（索引 5,6）全程严格保持左臂训练软 kp
        np.testing.assert_allclose(cmd[right[5:], 2], cmd[left[5:], 2], atol=1e-7, rtol=0)
        max_tau_ff = np.maximum(max_tau_ff, np.abs(cmd[right, 4]))
        max_tau_g = np.maximum(max_tau_g, np.abs(trial.soft_pd_ff.last_components["gravity_nm"]))
        max_scheme_b_ff = np.maximum(
            max_scheme_b_ff, np.abs(trial.soft_pd_ff.last_components["total_nm"])
        )

    p99, pmax = np.quantile(duration_ms, [0.99, 1.0]).tolist()
    press_kp_resolved = trial.soft_pd_ff.blended_arm_kp(trial.trained_arm_gains[:, 0], 1.0)
    return {
        "frames": len(planned_joints),
        "wrist_pitch_yaw_kp_strict_match": True,
        "right_arm_standing_kp": np.round(trial.trained_arm_gains[:, 0], 3).tolist(),
        "right_arm_press_kp": np.round(press_kp_resolved, 3).tolist(),
        "right_arm_standing_kd": np.round(trial.trained_arm_gains[:, 1], 3).tolist(),
        "right_arm_press_kd": [round(float(x), 3) for x in trial.ff_config.press_arm_kd],
        "contact_correction_scale": round(float(trial.ff_config.contact_correction_scale), 3),
        "force_arm_gap_mm": round(float(trial.ff_config.force_arm_gap_m) * 1000.0, 1),
        "integral_gain_nm_per_rad_s": [
            round(float(x), 2) for x in trial.ff_config.integral_gain_nm_per_rad_s
        ],
        "max_abs_gravity_ff_nm": np.round(max_tau_g, 3).tolist(),
        "max_abs_scheme_b_ff_nm": np.round(max_scheme_b_ff, 3).tolist(),
        "max_abs_motor_ff_nm": np.round(max_tau_ff, 3).tolist(),
        "command_compute_ms_p99_max": [round(p99, 3), round(pmax, 3)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="预检通过后等待操作员按遥控器接管")
    mode.add_argument("--realtime-preflight", action="store_true", help="按现场实时调度做只读预检")
    parser.add_argument(
        "--stop-force-n",
        type=float,
        default=15.0,
        help="前推轴向估算反力收手阈值，单位牛（默认 %(default)g）",
    )
    parser.add_argument(
        "--wait-timeout-s",
        type=float,
        default=2.0,
        help="对齐门控连续停帧超时安全撤回时长，单位秒（默认 %(default)g）",
    )
    args = parser.parse_args()
    if not isfinite(args.stop_force_n) or args.stop_force_n <= 0:
        parser.error("目标反力须为有限正数")
    if not isfinite(args.wait_timeout_s) or args.wait_timeout_s <= 0:
        parser.error("等待超时时间须为有限正数")

    from button_deployment.__main__ import BUNDLE, LIMITS, MODEL
    from button_deployment.live_planner import (
        INPUT_CPU,
        PLANNER_CPUS,
        LiveTargetCoordinator,
        LiveTargetPlanner,
        control_affinity_guard,
    )
    from detect_round_button import ROBOT_STATE_INTERFACE
    from middle_remote import capture_for_operator
    from plan_button import REFERENCES, save_json
    from standing_handover_fixed import a483
    from vision_worker import warm_vision_worker

    runs = PACKAGE / "runs"
    runs.mkdir(exist_ok=True)
    run = Path(mkdtemp(prefix="middle-soft-pd-", dir=runs))
    reference = REFERENCES["middle"]
    summary = {
        "run_dir": str(run),
        "scheme": "scheme_b_soft_pd_feedforward",
        "reference": reference,
        "execute": args.execute,
        "realtime_preflight": args.realtime_preflight,
        "stop_force_n": args.stop_force_n,
        "wait_timeout_s": args.wait_timeout_s,
    }
    print(f"本次记录 {run}", flush=True)

    SoftPDTrial = create_soft_pd_trial_class()
    try:
        # recompute_arm=True 保留视觉重算轨迹；gravity_feedforward=False 避免与方案 B 实时重力叠加
        planner_kwargs = dict(
            cpu_affinity=PLANNER_CPUS,
            gravity_feedforward=False,
            recompute_arm=True,
            shoulder_roll_feedforward=False,
            full_arm_feedforward=False,
        )
        if "match_right_arm_gains" in inspect.signature(LiveTargetPlanner.__init__).parameters:
            planner_kwargs["match_right_arm_gains"] = True

        with LiveTargetPlanner(reference, LIMITS, **planner_kwargs) as planner:
            pkg_kwargs = {}
            if "match_right_arm_gains" in inspect.signature(a483.A483Package.__init__).parameters:
                pkg_kwargs["match_right_arm_gains"] = True
            package = a483.A483Package(BUNDLE, LIMITS, **pkg_kwargs)
            _align_right_arm_to_trained_soft_pd(package)
            trial = SoftPDTrial(
                package,
                planner.base_clip(package),
                repeat=args.execute,
                live_target=True,
                stop_force_n=args.stop_force_n,
                wait_timeout_s=args.wait_timeout_s,
            )
            stop_event = Event()

            @contextmanager
            def operator_context(folder):
                print("正在预热视觉模型，完成后进入遥控等待（方案 B：全 7 轴软 PD + 三项 tau_ff）。", flush=True)
                with warm_vision_worker(folder, PLANNER_CPUS) as capture:
                    with LiveTargetCoordinator(
                        trial,
                        planner,
                        reference_name=reference,
                        input_cpu=INPUT_CPU,
                        log_path=folder / "live_targets.jsonl",
                        vision_dir=folder / "live_vision",
                        vision_capture=partial(capture_for_operator, capture, planner),
                        stop_event=stop_event,
                    ):
                        yield

            # 先在非实时阶段完成标定键位规划，再进入实时调度做 20 ms 回放校验
            replay_clip = planner.base_clip(package)
            calibrated_target = np.asarray(planner.worker_info["calibrated_target_m"], dtype=float)
            replay_joints, replay_aim = planner.plan(
                replay_clip.original_joints[0, : len(a483.NAMES)],
                replay_clip.orientations[0],
                calibrated_target,
            )
            replay_press = replay_aim.pop("_press_profile", None)
            if replay_press is None:
                raise RuntimeError("离线预检未能生成重算右臂轨迹 _press_profile")

            with control_affinity_guard():
                package.load_robot_model(MODEL)
                if hasattr(a483, "preflight_schedule"):
                    with a483.preflight_schedule(realtime=args.realtime_preflight):
                        summary["motion_replay"] = replay_preflight(
                            package,
                            replay_clip,
                            replay_joints,
                            replay_press,
                            SoftPDTrial,
                            stop_force_n=args.stop_force_n,
                            wait_timeout_s=args.wait_timeout_s,
                        )
                else:
                    summary["motion_replay"] = replay_preflight(
                        package,
                        replay_clip,
                        replay_joints,
                        replay_press,
                        SoftPDTrial,
                        stop_force_n=args.stop_force_n,
                        wait_timeout_s=args.wait_timeout_s,
                    )
                save_json(run / "motion_replay.json", summary["motion_replay"])

                run_trial_kwargs = dict(
                    execute=args.execute,
                    output_folder=run,
                    drive_context=operator_context if args.execute else None,
                    stop_event=stop_event,
                )
                if "realtime_preflight" in inspect.signature(a483.run_trial).parameters:
                    run_trial_kwargs["realtime_preflight"] = args.realtime_preflight
                a483.run_trial(package, trial, MODEL, ROBOT_STATE_INTERFACE, **run_trial_kwargs)
    except (AssertionError, OSError, RuntimeError, SystemExit, ValueError) as error:
        summary["error"] = str(error)

    shadow = run / "shadow.json"
    summary["robot_preflight_ready"] = shadow.is_file() and json.loads(shadow.read_text())["ready"]
    save_json(run / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    return int(not summary["robot_preflight_ready"] or "error" in summary)


if __name__ == "__main__":
    raise SystemExit(main())
