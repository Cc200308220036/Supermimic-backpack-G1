"""方案 B 全身闭环 MuJoCo 对比验证与压力测试。

复现真机 middle-live --recompute-arm 在真机等效右臂阻力下的跟踪行为，并对比：
  1. A_high_pd       : 旧高刚度 PRESS_ARM_GAINS (80/8, 80/3, 40/1.5) + 原离线重力前馈
  2. B_soft_pd_orig  : 直接降回训练软 PD (14.25/0.91) + 原离线重力前馈（复现 nozi3vzv 停帧）
  3. C_partial_70_5  : 仅肩俯仰/侧摆/肘提至 (70/5)，其余保持训练软 PD（复现右肩侧摆 70-5 补丁）
  4. D_scheme_b_cap  : 方案 B（全 7 轴训练软 PD + tau_ff 三项前馈）+ 弹簧键帽 + 15 N 反力收手
  5. D_scheme_b_wall : 方案 B + 硬墙碰撞 + 15 N 反力收手
  6. D_scheme_b_air  : 方案 B + 空推（验证无误触发、平稳回站）
  7. D_scheme_b_heavy: 方案 B + 超重异常阻力（验证限幅保护 + 超时安全撤回不卡死）
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

HERE = Path(__file__).resolve().parent
HARNESS_DIR = HERE.parent
WORKSPACE = HARNESS_DIR.parent
ZIP_BUNDLE = HARNESS_DIR / "按键反力触发收手_仿真复现.zip"
ASSETS_DIR = HERE / "_sim_assets"
RESULTS_DIR = HERE / "results"

# 源自掌心朝内真机实验静差反算的肩三轴+肘等效阻力，外加轻度手腕拖拽（单位 Nm）
REAL_ROBOT_ARM_LOAD_NM = np.array([0.73, 0.47, 0.87, 0.49, 0.10, 0.08, 0.08], dtype=float)
HEAVY_ABNORMAL_LOAD_NM = np.array([1.60, 1.10, 1.70, 2.20, 0.25, 0.20, 0.20], dtype=float)


def ensure_assets() -> Path:
    """将仿真复现资产解压到本实验目录内部，不改动工作区已有文件。"""
    sim_root = ASSETS_DIR / "反力收手仿真"
    if not (sim_root / "trial.npz").exists():
        ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ZIP_BUNDLE) as zf:
            zf.extractall(ASSETS_DIR)
    return sim_root


def build_fast_policy_infer():
    """用与 policy_motion.onnx 数值一致（误差 < 2e-6）的 PyTorch actor.pt 加速仿真推理。"""
    blr = str(WORKSPACE / "button_latent_rl")
    sm = str(WORKSPACE / "supermimic-main/src")
    sys.path[:0] = [blr, sm]
    from env.latent_decoder_action import LatentDecoderAction
    if blr in sys.path:
        sys.path.remove(blr)

    dec = LatentDecoderAction(1, "cpu")
    dec.eval()

    def infer(history: np.ndarray, goal: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            h = torch.as_tensor(history, dtype=torch.float32)
            g = torch.as_tensor(goal, dtype=torch.float32)
            norm = dec.obs_normalizer(h).flatten(1)
            z = dec.motion_encoder(dec.motion_normalizer(g)).tanh()
            out = dec.decoder(torch.cat((z, norm), 1))
            return out[0].numpy()

    return infer


def run_case(
    case_name: str,
    mode_kind: str,
    *,
    fixture: str = "cap",
    threshold_n: float = 15.0,
    arm_load_nm: np.ndarray | None = None,
    arm_delay_ticks: int = 0,
    wait_timeout_s: float | None = None,
    record_video_states: bool = False,
    infer_fn=None,
) -> tuple[dict, dict]:
    sim_root = ensure_assets()
    review = sim_root / "controller"
    ordered_paths = [
        str(HERE),
        str(sim_root),
        str(review),
        str(review / "motion/G1_work"),
        str(WORKSPACE / "G1_work"),
        str(WORKSPACE / "supermimic-main/src"),
        str(WORKSPACE / "mjlab_research/src"),
    ]
    for p in reversed(ordered_paths):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    from button_deployment.__main__ import BUNDLE, LIMITS, load_calibrated_clip
    from reaction import PushReaction
    from return_profile import ContactReturn
    from soft_pd_feedforward import SoftPDConfig, SoftPDFeedforward
    from standing_handover import simulate as scene
    from standing_handover_fixed import a483
    from standing_handover_fixed.a483_reach import (
        KINEMATICS,
        MAX_ERROR_M,
        RIGHT_ARM_JOINTS,
        right_hand_endpoint,
    )
    from standing_handover_fixed.control import smoothstep
    from standing_handover_fixed.geometry import rotation
    from standing_handover_fixed.robot_standing import StandingPlan, predicted_torque

    f = np.load(sim_root / "trial.npz", allow_pickle=False)
    course = json.loads(str(f["course"]))
    profile = {k: f[k] for k in ("position", "blend", "body", "base", "feedback")}
    profile["staged_approach"] = course

    pkg = a483.A483Package(BUNDLE, LIMITS)
    entry, clip, _ = load_calibrated_clip(pkg, str(f["reference"].item()))
    left_arm_joints = [
        a483.NAMES.index(a483.NAMES[i].replace("right_", "left_"))
        for i in RIGHT_ARM_JOINTS
    ]
    right_arm_joints = RIGHT_ARM_JOINTS.tolist()

    # 软 PD / 混合 PD 模式下，站立期右臂增益与左臂训练 PD 对齐（与真机补丁一致）
    if mode_kind in ("soft_pd_orig", "partial_70_5", "scheme_b"):
        pkg.motor.kp[right_arm_joints] = pkg.motor.kp[left_arm_joints]
        pkg.motor.kd[right_arm_joints] = pkg.motor.kd[left_arm_joints]
        pkg.motor.arm_damping = {"right_shoulder_pitch_joint": 0.0, "right_elbow_joint": 0.0}

    def add_fixture(spec):
        body = spec.worldbody.add_body(name="target_support", mocap=True)
        z = f["target"][2]
        geom = mujoco.mjtGeom
        thick = 0.02
        half_h = (z - 0.033) / 2
        if fixture == "wall":
            body.add_geom(
                name="test_wall",
                type=geom.mjGEOM_BOX,
                pos=[0.02, 0, 0],
                size=[0.02, 0.20, 0.34],
                rgba=[0.5, 0.5, 0.5, 1],
                contype=1,
                conaffinity=1,
            )
        body.add_geom(
            name="pole",
            type=geom.mjGEOM_BOX,
            pos=[thick, 0, half_h - z],
            size=[thick, 0.018, half_h],
            rgba=[0.25, 0.32, 0.37, 1],
            contype=1,
            conaffinity=1,
        )
        body.add_geom(
            name="stand_base",
            type=geom.mjGEOM_BOX,
            pos=[0.03, 0, 0.008 - z],
            size=[0.082, 0.068, 0.008],
            rgba=[0.19, 0.26, 0.30, 1],
            contype=1,
            conaffinity=1,
        )
        body.add_geom(
            name="button_mount",
            type=geom.mjGEOM_CYLINDER,
            zaxis=[1, 0, 0],
            pos=[0.035, 0, 0],
            size=[0.037, 0.01, 0],
            rgba=[0.48, 0.52, 0.55, 1],
            contype=1,
            conaffinity=1,
        )
        slider = body.add_body(name="button", pos=[0.005, 0, 0])
        slider.add_joint(
            name="travel",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[1, 0, 0],
            limited=True,
            range=[0, 0.02],
            stiffness=350,
            damping=5,
        )
        slider.add_geom(
            name="cap",
            type=geom.mjGEOM_CYLINDER,
            zaxis=[1, 0, 0],
            size=[0.03, 0.005, 0],
            mass=0.045,
            rgba=[0.06, 0.43, 0.85, 1],
            contype=1,
            conaffinity=1,
        )
        for key in spec.keys:
            key.qpos = [*key.qpos, 0.0]
        spec.visual.global_.offwidth = 1024
        spec.visual.global_.offheight = 720

    _, ctrl, feet, _, _ = scene.build_scene(add_fixture)
    m = ctrl.model
    m.opt.noslip_iterations = 10
    mode = np.ones(29)
    logged = json.loads((sim_root / "start.json").read_text())
    prev = logged[-1]
    initial = np.asarray(prev["state"])
    data = scene.initialize(
        m,
        ctrl,
        set.union(*ctrl.foot_geoms),
        dict(
            joint_position_rad=initial[:, 0],
            joint_velocity_rad_s=initial[:, 1],
            pelvis_quaternion_wxyz=prev["quaternion_wxyz"],
        ),
    )
    yaw = course["anchor_yaw"]
    anchor_rot = Rotation.from_euler("z", yaw)
    center = data.site_xpos[feet, :2].mean(axis=0)
    pedestal = np.r_[center, 0.0] + anchor_rot.apply(f["target"])
    mocap = m.body("target_support").mocapid.item()
    data.mocap_pos[mocap] = pedestal
    data.mocap_quat[mocap] = anchor_rot.as_quat(scalar_first=True)
    if fixture == "air":
        data.mocap_pos[mocap] += anchor_rot.apply([1.0, 0.0, 0.0])
    mujoco.mj_forward(m, data)

    # 构造带等待超时保护和模式切换的 Trial 子类
    kin_model = mujoco.MjModel.from_xml_path(str(KINEMATICS))
    scheme_b_ff = (
        SoftPDFeedforward(kin_model, a483.NAMES, right_arm_joints, pkg.dt, SoftPDConfig())
        if mode_kind == "scheme_b"
        else None
    )

    # 准备不同模式的按压增益表
    trained_arm_gains = np.column_stack(
        (pkg.motor.kp[left_arm_joints], pkg.motor.kd[left_arm_joints])
    )
    if mode_kind == "high_pd":
        press_target_gains = a483.PRESS_ARM_GAINS.copy()
    elif mode_kind == "partial_70_5":
        press_target_gains = trained_arm_gains.copy()
        for j_idx in (0, 1, 3):  # shoulder_pitch, shoulder_roll, elbow
            press_target_gains[j_idx] = (70.0, 5.0)
    else:
        press_target_gains = trained_arm_gains.copy()

    class ExperimentTrial(a483.A483Trial):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.current_hand_gap_m = None
            self.current_estimated_force_n = None
            self.current_waiting = False
            self.last_ff_components = None
            self._prev_planned_step = None

        def command(self, state, base, gyro, now_ns, *, infer):
            q, dq = state[:, 0], state[:, 1]
            motor = self.package.motor
            gains = np.column_stack((motor.kp, motor.kd))
            if self.phase == a483.PLAY:
                speed = np.abs(dq[a483.ANKLE_PITCHES])
                gains[a483.ANKLE_PITCHES, 1] += 2.0 + 6.0 * np.clip((speed - 0.4) / 1.2, 0, 1)
            if self.repeat and self.phase in (a483.END_HOLD, a483.FIXED_STAND_VERIFIED):
                speed = np.abs(dq[a483.ANKLE_ROLLS])
                gains[a483.ANKLE_ROLLS, 1] += 2.0 + 6.0 * np.clip((speed - 0.15) / 0.35, 0, 1)

            model = self.plan.control
            model.observe(q, dq, base, gyro)
            raw = model.target(self.plan.reference, base, infer)

            support_torque = np.zeros_like(q)
            if self.phase == a483.PLAY:
                press = self._play_press
                if press is not None:
                    weight = float(press.blend[self.step])
                    # 1. 右臂增益设置：方案 B 按接管权重平滑过渡肩肘温和刚度（腕部严格全软）与液压阻尼
                    if mode_kind in ("high_pd", "partial_70_5"):
                        gains[right_arm_joints] = (
                            gains[right_arm_joints]
                            + weight * (press_target_gains - gains[right_arm_joints])
                        )
                    elif scheme_b_ff is not None:
                        gains[right_arm_joints, 0] = scheme_b_ff.blended_arm_kp(
                            trained_arm_gains[:, 0], weight
                        )
                        gains[right_arm_joints, 1] = scheme_b_ff.blended_arm_kd(
                            trained_arm_gains[:, 1], weight
                        )
                    else:
                        gains[right_arm_joints] = trained_arm_gains

                    # 2. 右臂几何位置覆写（所有模式共用完全相同的 PressProfile.apply）
                    press.apply(self.step, raw, q, dq, base, gains, motor)

                    # 3. 前馈力矩计算
                    if scheme_b_ff is not None:
                        raw[right_arm_joints] = scheme_b_ff.clamp_target_with_margin(
                            raw[right_arm_joints],
                            motor.lower[right_arm_joints],
                            motor.upper[right_arm_joints],
                        )
                        lifted_step, align_step, press_step, withdraw_step, _ = press.course
                        in_slow_push = (
                            not press.released
                            and not self.current_waiting
                            and align_step <= self.step <= press_step
                        )
                        if press.released or self.current_waiting or self.step <= 0:
                            planned_vel = np.zeros(7, dtype=float)
                        elif in_slow_push:
                            approach_ticks = max(1, int(getattr(press, "approach_ticks", 1)))
                            planned_vel = (
                                press.position[self.step] - press.position[self.step - 1]
                            ) / (approach_ticks * self.package.dt)
                        elif self._prev_planned_step == self.step:
                            planned_vel = np.zeros(7, dtype=float)
                        else:
                            planned_vel = (
                                press.position[self.step] - press.position[self.step - 1]
                            ) / self.package.dt
                        self._prev_planned_step = self.step
                        tau_arm = scheme_b_ff.compute(
                            q=q,
                            dq=dq,
                            base_rotation=base,
                            q_target_arm=raw[right_arm_joints],
                            prev_target_arm=motor.previous[right_arm_joints],
                            kd_arm=gains[right_arm_joints, 1],
                            arm_step_limit=press.arm_step_limit,
                            blend=weight,
                            torque_limit_arm=motor.torque_limit[right_arm_joints],
                            lower_arm=motor.lower[right_arm_joints],
                            upper_arm=motor.upper[right_arm_joints],
                            planned_vel_arm=planned_vel,
                            hand_gap_m=self.current_hand_gap_m,
                            estimated_force_n=self.current_estimated_force_n,
                            allow_integral=self.step >= 30,
                            returning=bool(press.released),
                            withdrawing=self.step >= withdraw_step,
                        )
                        support_torque[right_arm_joints] = tau_arm
                        self.last_ff_components = scheme_b_ff.last_components
                    else:
                        if self._play_gravity_torque_nm is not None:
                            g_step = getattr(press, "gravity_step", None)
                            support_torque = self._play_gravity_torque_nm[
                                self.step if g_step is None else g_step
                            ].copy()
                        course_steps = press.course
                        if course_steps is not None and course_steps[1] < self.step <= course_steps[2]:
                            joint = a483.RIGHT_SHOULDER_PITCH
                            travel = np.clip(
                                raw[joint] - motor.previous[joint],
                                -press.arm_step_limit,
                                press.arm_step_limit,
                            )
                            support_torque[joint] += gains[joint, 1] * travel / self.package.dt
            elif self.end_hold_ns is not None:
                progress = smoothstep((now_ns - self.end_hold_ns) / a483.HOLD_NS)
                joints = a483.REPEAT_SETTLE_JOINTS if self.repeat else [a483.LEFT_WRIST_PITCH]
                trim_limit = np.deg2rad(2.5)
                error = self.final.q[joints] - raw[joints]
                raw[joints] += progress * np.clip(error, -trim_limit, trim_limit)

            target, feedforward = motor.update(
                raw, q, dq, gains=gains.T, support_torque=support_torque,
                limit_left_knee=self.phase == a483.PLAY or self.end_hold_ns is not None,
            )
            return np.column_stack(
                (target, np.zeros_like(target), gains, feedforward, self.plan.original[:, 5])
            )

    trial = ExperimentTrial(pkg, clip, repeat=True, live_target=True)
    measured = scene.joint_feedback(ctrl, data, mode)
    stand = trial.reference_for(f["base0"])
    plan = StandingPlan(pkg, np.array(prev["command"]), measured, f["base0"], reference=stand)
    trial.begin(plan, SimpleNamespace(remote=lambda: (0, 0, False)), 0)
    trial._align_heading(f["base0"])
    clip.joints = f["joints"]
    trial.handover_ns = 0
    trial.phase = a483.PLAY
    plan.reference = clip
    monitor = ContactReturn(profile, len(clip.joints), pkg.motor, threshold_n, approach_ticks=4)
    if scheme_b_ff is not None and scheme_b_ff.config.contact_correction_scale != 1.0:
        cc_scale = float(scheme_b_ff.config.contact_correction_scale)
        orig_cc = monitor.geometry.contact_correction

        def wrapped_cc(q_in, base_in, height, press_fraction, *, lateral_target=None):
            full = orig_cc(q_in, base_in, height, press_fraction, lateral_target=lateral_target)
            if press_fraction == 0.0:
                return cc_scale * full
            tip, _ = monitor.geometry.measure(q_in, base_in)
            h_bias = float(tip[2] - 0.25 * MAX_ERROR_M * press_fraction)
            lat_zero = float(tip[1]) if lateral_target is not None else None
            bias_only = orig_cc(q_in, base_in, h_bias, press_fraction, lateral_target=lat_zero)
            return bias_only + cc_scale * (full - bias_only)

        monitor.geometry.contact_correction = wrapped_cc
    trial._play_press = monitor
    geometry = monitor.geometry
    fromworld = monitor.from_world

    # 原离线重力前馈（用于 A/B/C 对照组）
    trial._play_gravity_torque_nm = np.zeros((len(clip.joints), 29))
    g_indices = [a483.NAMES.index(str(name)) for name in f["gravity_names"]]
    trial._play_gravity_torque_nm[:, g_indices] = f["gravity"]

    for row in logged:
        s = np.array(row["state"])
        plan.control.observe(
            s[:, 0], s[:, 1], rotation(row["quaternion_wxyz"]), np.array(row["gyroscope_rad_s"])
        )
        plan.control.record_position_target(np.asarray(row["command"])[:, 0])
    pkg.motor.previous = np.array(prev["command"])[:, 0].copy()
    plan.anchor = pkg.geometry.separation(initial[:, 0], rotation(data.qpos[3:7]))

    effort = PushReaction(yaw, pkg.dt)
    surfaces = {m.geom(n).id for n in ("pole", "stand_base", "button_mount")}
    cap = m.geom("cap").id
    if fixture == "wall":
        surfaces.add(m.geom("test_wall").id)
        for name in ("pole", "cap", "button_mount"):
            idx = m.geom(name).id
            m.geom_contype[idx] = 0
            m.geom_conaffinity[idx] = 0
    hand = m.geom("robot/right_hand_collision").id
    arm_dofs = ctrl.qvel[right_arm_joints]

    torque_samples = []
    cmd_queue = deque([np.array(prev["command"]) for _ in range(max(arm_delay_ticks, 0))])
    substeps = round(pkg.dt / m.opt.timestep)
    records = {
        "time_s": [],
        "step": [],
        "phase": [],
        "wait_msg": [],
        "tip_err_xyz_mm": [],
        "yz_err_mm": [],
        "hand_gap_mm": [],
        "est_force_n": [],
        "true_contact_force_n": [],
        "button_travel_mm": [],
        "q_arm_deg": [],
        "cmd_arm_deg": [],
        "tau_arm_nm": [],
        "tau_ff_arm_nm": [],
        "tau_g_nm": [],
        "tau_v_nm": [],
        "tau_i_nm": [],
        "kp_arm": [],
        "kd_arm": [],
        "dq_arm_rad_s": [],
        "gyro_rad_s": [],
    }
    video_qpos = []
    touch_parts = set()
    peak_slide = 0.0
    stat = ""
    consecutive_wait = 0
    previous_step = -1
    timeout_triggered = False
    wait_timeout_ticks = None if wait_timeout_s is None else round(wait_timeout_s / pkg.dt)

    for tick in range(1800):
        t = round(tick * pkg.dt * 1e9)
        state = scene.joint_feedback(ctrl, data, mode)
        base = rotation(data.qpos[3:7])
        gyro = data.sensor(ctrl.gyro).data.copy()
        feedback = state.copy()
        if torque_samples:
            feedback[:, 2] = np.mean(torque_samples, axis=0)
        torque_samples.clear()
        estimate = effort.estimate(feedback, base, gyro)

        tip_meas, front_meas = geometry.measure(state[:, 0], fromworld @ base)
        hand_gap_m = float(f["target"][0] - front_meas)
        trial.current_hand_gap_m = hand_gap_m
        trial.current_estimated_force_n = estimate

        if trial.phase == a483.PLAY and tick > 0:
            monitor.take_sample(trial.step, state, estimate, tick)
        metrics = (
            {}
            if tick == 0
            else trial.update(
                state,
                base,
                gyro,
                t,
                foot_separation=data.site_xpos[feet[0]] - data.site_xpos[feet[1]],
            )
        )

        step = trial.step if trial.phase == a483.PLAY else len(clip.joints)
        wait = metrics.get("press_wait", "")
        trial.current_waiting = bool(wait and wait != "放慢前推")

        # 仅在方案 B / 指定超时时启用安全等待超时撤回，避免无限死锁
        is_align_stall = bool(wait and wait != "放慢前推" and step == previous_step)
        consecutive_wait = consecutive_wait + 1 if is_align_stall else 0
        previous_step = step

        if (
            wait_timeout_ticks is not None
            and is_align_stall
            and consecutive_wait >= wait_timeout_ticks
            and not monitor.released
            and trial.phase == a483.PLAY
        ):
            monitor.released = True
            monitor.arm_step_limit = monitor.original_limit
            monitor.trigger = (tick, step + 1, estimate)
            timeout_triggered = True
            if monitor.history:
                monitor.gravity_step, monitor.retract_q = monitor.history.pop()
            else:
                # 尚未进入前推采样时直接回退至撤离段并平滑落臂
                trial.step = max(trial.step, monitor.course[3])
                clip.frame = trial.step

        # 对照组若卡死超过 12 秒（600 拍）则提前结束仿真并记录卡死
        if consecutive_wait >= 600:
            stat = f"卡死停帧：在第 {step + 1} 帧连续等待超过 12 秒（{wait}）"
            break

        if step == len(clip.joints) and trial.phase == a483.FIXED_STAND_VERIFIED:
            stat = "超时安全撤回并站稳" if timeout_triggered else "完成全流程并站稳"
            break

        try:
            command = trial.command(state, base, gyro, t, infer=infer_fn)
            trial.target_written(trial.phase, trial.step, t)
            if arm_delay_ticks > 0:
                cmd_queue.append(command.copy())
                delayed = cmd_queue.popleft()
                active_command = command.copy()
                active_command[right_arm_joints] = delayed[right_arm_joints]
            else:
                active_command = command

            # 施加真机等效右臂未建模阻力（随抬手接管权重平滑引入）
            if arm_load_nm is not None and trial.phase == a483.PLAY:
                load_w = float(monitor.blend[min(trial.step, len(monitor.blend) - 1)])
                applied_load = load_w * arm_load_nm
            else:
                applied_load = np.zeros(7)

            step_true_force = 0.0
            for _ in range(substeps):
                state_sub = scene.joint_feedback(ctrl, data, mode)
                problem = pkg.motor.check_feedback(
                    state_sub[:, 0], state_sub[:, 1], state_sub[:, 2], data.xmat[ctrl.anchor, 8]
                )
                if problem:
                    raise RuntimeError(problem)
                pkg.validate_frame(command, state_sub)
                data.ctrl[ctrl.ctrl] = predicted_torque(active_command, state_sub)
                data.qfrc_applied[arm_dofs] = applied_load
                mujoco.mj_step(m, data)
                torque_samples.append(data.actuator_force[ctrl.ctrl].copy())

                slide = float(data.qpos[m.joint("travel").qposadr.item()])
                peak_slide = max(peak_slide, slide)
                for cidx, c in enumerate(data.contact):
                    pair = set(c.geom)
                    if (pair & surfaces or cap in pair) and any(
                        m.geom(int(g)).name.startswith("robot/") for g in pair
                    ):
                        for g in pair:
                            gname = m.geom(int(g)).name
                            if not gname.startswith("robot/"):
                                touch_parts.add(gname)
                    if hand in c.geom and (pair & (surfaces | {cap})):
                        wrench = np.zeros(6)
                        mujoco.mj_contactForce(m, data, cidx, wrench)
                        vec = c.frame.reshape(3, 3).T @ wrench[:3]
                        f_axial = float(anchor_rot.inv().apply(vec)[0]) * (
                            1 if c.geom[0] == hand else -1
                        )
                        step_true_force = max(step_true_force, f_axial)

            data.qfrc_applied[arm_dofs] = 0.0
            mujoco.mj_forward(m, data)
        except (RuntimeError, ValueError) as exc:
            data.qfrc_applied[arm_dofs] = 0.0
            stat = f"保护触发停止：{exc}"
            break

        err_xyz_mm = (tip_meas - f["target"]) * 1000.0
        yz_err_mm = float(np.hypot(err_xyz_mm[1], err_xyz_mm[2]))
        slide_mm = float(data.qpos[m.joint("travel").qposadr.item()] * 1000.0)
        ff_comp = trial.last_ff_components or {}

        records["time_s"].append(tick * pkg.dt)
        records["step"].append(step + 1)
        records["phase"].append(trial.phase)
        records["wait_msg"].append(wait)
        records["tip_err_xyz_mm"].append(err_xyz_mm.tolist())
        records["yz_err_mm"].append(yz_err_mm)
        records["hand_gap_mm"].append(hand_gap_m * 1000.0)
        records["est_force_n"].append(estimate)
        records["true_contact_force_n"].append(step_true_force)
        records["button_travel_mm"].append(slide_mm)
        records["q_arm_deg"].append(np.rad2deg(state[right_arm_joints, 0]).tolist())
        records["cmd_arm_deg"].append(np.rad2deg(command[right_arm_joints, 0]).tolist())
        records["tau_arm_nm"].append(
            np.mean(torque_samples, axis=0)[right_arm_joints].tolist()
            if torque_samples
            else state[right_arm_joints, 2].tolist()
        )
        records["tau_ff_arm_nm"].append(command[right_arm_joints, 4].tolist())
        records["tau_g_nm"].append(
            ff_comp.get("gravity_nm", np.zeros(7)).tolist()
        )
        records["tau_v_nm"].append(
            ff_comp.get("velocity_nm", np.zeros(7)).tolist()
        )
        records["tau_i_nm"].append(
            ff_comp.get("integral_nm", np.zeros(7)).tolist()
        )
        records["kp_arm"].append(command[right_arm_joints, 2].tolist())
        records["kd_arm"].append(command[right_arm_joints, 3].tolist())
        records["dq_arm_rad_s"].append(state[right_arm_joints, 1].tolist())
        records["gyro_rad_s"].append(gyro.tolist())
        if record_video_states:
            video_qpos.append(data.qpos.copy())

    if not stat:
        stat = "运行至 36 秒上限结束"

    # 统计汇总指标
    steps_arr = np.asarray(records["step"])
    err_arr = np.asarray(records["tip_err_xyz_mm"])
    yz_arr = np.asarray(records["yz_err_mm"])
    q_arr = np.asarray(records["q_arm_deg"])
    cmd_arr = np.asarray(records["cmd_arm_deg"])
    tau_arr = np.asarray(records["tau_arm_nm"])
    dq_arr = np.asarray(records["dq_arm_rad_s"])
    gyro_arr = np.asarray(records["gyro_rad_s"])
    kp_arr = np.asarray(records["kp_arm"])
    kd_arr = np.asarray(records["kd_arm"])

    align_f, press_f = course["steps"][1] + 1, course["steps"][2] + 1
    push_mask = (steps_arr >= align_f) & (steps_arr <= press_f)
    active_mask = steps_arr < len(clip.joints)

    # 柔顺性/抖动指标：右臂力矩变化率 RMS（Nm/s）与关节加速度 RMS（deg/s^2）
    tau_rate_rms = (
        float(np.sqrt(np.mean((np.diff(tau_arr[active_mask], axis=0) / pkg.dt) ** 2)))
        if active_mask.sum() > 2
        else 0.0
    )
    arm_acc_rms_deg_s2 = (
        float(
            np.rad2deg(
                np.sqrt(np.mean((np.diff(dq_arr[active_mask], axis=0) / pkg.dt) ** 2))
            )
        )
        if active_mask.sum() > 2
        else 0.0
    )
    joint_track_err_deg = np.abs(q_arr - cmd_arr)

    summary = {
        "case": case_name,
        "mode": mode_kind,
        "fixture": fixture,
        "threshold_n": threshold_n,
        "arm_load_nm": None if arm_load_nm is None else arm_load_nm.tolist(),
        "status": stat,
        "left_right_kp_matched": bool(
            np.allclose(kp_arr, trained_arm_gains[:, 0], atol=1e-6)
        ),
        "left_right_pd_matched": bool(
            np.allclose(kp_arr, trained_arm_gains[:, 0], atol=1e-6)
            and np.allclose(kd_arr, trained_arm_gains[:, 1], atol=1e-6)
        ),
        "arm_delay_ticks": int(arm_delay_ticks),
        "max_arm_kp": [round(float(x), 2) for x in kp_arr.max(axis=0)],
        "max_arm_kd": [round(float(x), 2) for x in kd_arr.max(axis=0)],
        "total_wait_ticks_non_slow": int(
            sum(1 for w in records["wait_msg"] if w and w != "放慢前推")
        ),
        "total_wait_s_non_slow": round(
            sum(1 for w in records["wait_msg"] if w and w != "放慢前推") * pkg.dt, 2
        ),
        "max_reached_frame": int(steps_arr.max()) if len(steps_arr) else 0,
        "button_peak_travel_mm": round(peak_slide * 1000.0, 2),
        "button_pressed_ge_6mm": bool(peak_slide * 1000.0 >= 6.0),
        "peak_true_contact_force_n": round(
            float(np.max(records["true_contact_force_n"])), 2
        )
        if records["true_contact_force_n"]
        else 0.0,
        "return_trigger": None
        if monitor.trigger is None
        else {
            "time_s": round(monitor.trigger[0] * pkg.dt, 2),
            "frame": int(monitor.trigger[1]),
            "est_force_n": round(float(monitor.trigger[2]), 2),
            "timeout_triggered": timeout_triggered,
        },
        "contacts": sorted(touch_parts),
        "push_yz_error_median_mm": round(float(np.median(yz_arr[push_mask])), 2)
        if push_mask.any()
        else None,
        "push_y_ptp_std_mm": [
            round(float(np.ptp(err_arr[push_mask, 1])), 1),
            round(float(np.std(err_arr[push_mask, 1])), 2),
        ]
        if push_mask.any()
        else None,
        "push_z_ptp_std_mm": [
            round(float(np.ptp(err_arr[push_mask, 2])), 1),
            round(float(np.std(err_arr[push_mask, 2])), 2),
        ]
        if push_mask.any()
        else None,
        "push_z_error_median_mm": round(float(np.median(err_arr[push_mask, 2])), 2)
        if push_mask.any()
        else None,
        "push_joint_err_median_deg": [
            round(float(x), 2) for x in np.median(joint_track_err_deg[push_mask], axis=0)
        ]
        if push_mask.any()
        else None,
        "right_arm_torque_rate_rms_nm_s": round(tau_rate_rms, 2),
        "right_arm_accel_rms_deg_s2": round(arm_acc_rms_deg_s2, 1),
        "pelvis_peak_gyro_rad_s": round(
            float(np.linalg.norm(gyro_arr[active_mask], axis=1).max()), 3
        )
        if active_mask.any()
        else 0.0,
    }
    if scheme_b_ff is not None and len(records["tau_i_nm"]):
        tau_i_arr = np.asarray(records["tau_i_nm"])
        peak_idx = int(np.argmax(np.linalg.norm(tau_i_arr, axis=1)))
        summary["scheme_b_peak_integral_nm"] = [
            round(float(x), 3) for x in tau_i_arr[peak_idx]
        ]

    extra = {"records": records, "video_qpos": video_qpos, "model": m if record_video_states else None,
             "pedestal": pedestal, "anchor_rot": anchor_rot, "target_local": f["target"], "dt": pkg.dt}
    return summary, extra


def plot_comparison(all_traces: dict[str, dict], summaries: dict[str, dict], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    cjk_font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if cjk_font.exists():
        fm.fontManager.addfont(str(cjk_font))
        font_name = fm.FontProperties(fname=str(cjk_font)).get_name()
        plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    cases = [
        ("B_soft_pd_orig", "原软PD+50%离线重力 (复现卡死)", "#C0392B", "--"),
        ("C_partial_70_5", "部分70/5+其余软PD (最新补丁)", "#D9822B", "-."),
        ("A_high_pd", "旧全臂高刚度 80/8 (偏硬)", "#6B7280", ":"),
        ("D_scheme_b_cap", "方案B(选项B): 温和kp32+液压kd3.4+三项tau_ff (推荐)", "#0F766E", "-"),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(15.5, 13.5), constrained_layout=True)
    fig.suptitle(
        "方案 B（选项 B：肩肘温和 kp 32/24/30 + 腕部全软 + 液压 kd + 三项前馈）全身闭环对比",
        fontsize=14,
        fontweight="bold",
    )

    # 左列：跟踪性能对比（参考帧、键面合成偏差、Z高度偏差、键帽行程）
    for key, label, color, ls in cases:
        rec = all_traces[key]
        t = np.asarray(rec["time_s"])
        step = np.asarray(rec["step"])
        yz = np.asarray(rec["yz_err_mm"])
        z = np.asarray(rec["tip_err_xyz_mm"])[:, 2]
        travel = np.asarray(rec["button_travel_mm"])
        lw = 2.4 if key == "D_scheme_b_cap" else 1.7

        axes[0, 0].plot(t, step, label=label, color=color, linestyle=ls, linewidth=lw)
        axes[1, 0].plot(t, yz, label=label, color=color, linestyle=ls, linewidth=lw)
        axes[2, 0].plot(t, z, label=label, color=color, linestyle=ls, linewidth=lw)
        axes[3, 0].plot(t, travel, label=label, color=color, linestyle=ls, linewidth=lw)

    axes[0, 0].axhline(122, color="#9CA3AF", linestyle="--", linewidth=1, label="第 122 帧计划按压点")
    axes[0, 0].set_title("1. 参考帧推进（停滞 = 被 10 mm 门控卡死）")
    axes[0, 0].set_ylabel("参考帧")
    axes[0, 0].legend(fontsize=8.5, loc="lower right")
    axes[0, 0].grid(alpha=0.25)

    axes[1, 0].axhline(10.0, color="#DC2626", linestyle="--", linewidth=1.2, label="10 mm 推进门控线")
    axes[1, 0].set_title("2. 指尖键面合成偏差（Y-Z）")
    axes[1, 0].set_ylabel("偏差 (mm)")
    axes[1, 0].set_ylim(0, 35)
    axes[1, 0].legend(fontsize=8.5, loc="upper right")
    axes[1, 0].grid(alpha=0.25)

    axes[2, 0].axhline(0.0, color="#9CA3AF", linestyle="-", linewidth=0.8)
    axes[2, 0].axhline(-10.0, color="#DC2626", linestyle="--", linewidth=1.0)
    axes[2, 0].set_title("3. 指尖高度偏差 Z（负值 = 掉高下垂）")
    axes[2, 0].set_ylabel("Z 偏差 (mm)")
    axes[2, 0].set_ylim(-32, 12)
    axes[2, 0].grid(alpha=0.25)

    axes[3, 0].axhline(6.0, color="#16A34A", linestyle="--", linewidth=1.2, label="6 mm 有效触发线")
    axes[3, 0].set_title("4. 真实键帽压入行程")
    axes[3, 0].set_ylabel("行程 (mm)")
    axes[3, 0].set_xlabel("动作开始后时间 (秒)")
    axes[3, 0].legend(fontsize=8.5, loc="upper right")
    axes[3, 0].grid(alpha=0.25)

    # 右列：方案 B 内部机理与柔顺性对比
    rec_b = all_traces["D_scheme_b_cap"]
    t_b = np.asarray(rec_b["time_s"])
    q_err_b = np.asarray(rec_b["q_arm_deg"]) - np.asarray(rec_b["cmd_arm_deg"])
    joint_labels = ["右肩俯仰", "右肩侧摆", "右肩偏航", "右肘"]
    j_colors = ["#1D4ED8", "#EA580C", "#7C3AED", "#059669"]

    for idx, (jname, col) in enumerate(zip(joint_labels, j_colors)):
        axes[0, 1].plot(t_b, q_err_b[:, idx], label=jname, color=col, linewidth=1.8)
    axes[0, 1].axhline(0, color="#9CA3AF", linewidth=0.8)
    axes[0, 1].set_title("5. 方案 B 关节实测与指令差值（q - q_cmd，全 7 轴软 PD）")
    axes[0, 1].set_ylabel("角度误差 (度)")
    axes[0, 1].legend(fontsize=8.5, ncol=2)
    axes[0, 1].grid(alpha=0.25)

    tau_i = np.asarray(rec_b["tau_i_nm"])
    for idx, (jname, col) in enumerate(zip(joint_labels, j_colors)):
        axes[1, 1].plot(t_b, tau_i[:, idx], label=f"{jname} 积分", color=col, linewidth=1.8)
    axes[1, 1].axhline(0, color="#9CA3AF", linewidth=0.8)
    axes[1, 1].set_title("6. 方案 B 低速力矩积分项 tau_I（吃掉真机阻力并在撤手淡出）")
    axes[1, 1].set_ylabel("积分前馈 (Nm)")
    axes[1, 1].legend(fontsize=8.5, ncol=2)
    axes[1, 1].grid(alpha=0.25)

    # 7. 右臂力矩平滑度对比（方案 B vs 旧高刚度 80/8）
    rec_hi = all_traces["A_high_pd"]
    t_hi = np.asarray(rec_hi["time_s"])
    axes[2, 1].plot(
        t_hi,
        np.asarray(rec_hi["tau_arm_nm"])[:, 0],
        label=f"旧高刚度80/8 右肩俯仰 (力矩变化率RMS={summaries['A_high_pd']['right_arm_torque_rate_rms_nm_s']} Nm/s)",
        color="#6B7280",
        linestyle=":",
        linewidth=1.8,
    )
    axes[2, 1].plot(
        t_b,
        np.asarray(rec_b["tau_arm_nm"])[:, 0],
        label=f"方案B软PD 右肩俯仰 (力矩变化率RMS={summaries['D_scheme_b_cap']['right_arm_torque_rate_rms_nm_s']} Nm/s)",
        color="#0F766E",
        linewidth=2.0,
    )
    axes[2, 1].plot(
        t_b,
        np.asarray(rec_b["tau_ff_arm_nm"])[:, 0],
        label="方案B tau_ff 总前馈 (重力+速度+积分)",
        color="#2563EB",
        linestyle="--",
        linewidth=1.5,
    )
    axes[2, 1].set_title("7. 柔顺性对比：右肩俯仰总输出力矩与前馈分担")
    axes[2, 1].set_ylabel("力矩 (Nm)")
    axes[2, 1].legend(fontsize=8.2)
    axes[2, 1].grid(alpha=0.25)

    # 8. 方案 B 估算前向反力 vs 真实接触力
    axes[3, 1].plot(
        t_b, rec_b["est_force_n"], label="力矩估算前向反力 (PushReaction)", color="#0F766E", linewidth=1.8
    )
    axes[3, 1].plot(
        t_b, rec_b["true_contact_force_n"], label="仿真真实接触反力", color="#2563EB", linestyle="--", linewidth=1.5
    )
    axes[3, 1].axhline(15.0, color="#DC2626", linestyle="--", linewidth=1.2, label="15 N 收手阈值")
    axes[3, 1].set_title("8. 方案 B 反力估算与 15 N 触键收手验证")
    axes[3, 1].set_ylabel("轴向反力 (N)")
    axes[3, 1].set_xlabel("动作开始后时间 (秒)")
    axes[3, 1].legend(fontsize=8.5)
    axes[3, 1].grid(alpha=0.25)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def render_dual_video(extra: dict, out_mp4: Path, heading: str) -> None:
    import subprocess
    from PIL import Image, ImageDraw, ImageFont

    model = extra["model"]
    qpos_seq = extra["video_qpos"]
    rec = extra["records"]
    pedestal = extra["pedestal"]
    anchor_rot = extra["anchor_rot"]
    dt = extra["dt"]

    data = mujoco.MjData(model)
    mocap = model.body("target_support").mocapid.item()
    width, height, fps = 640, 520, 25
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)

    yaw_deg = float(np.rad2deg(np.arctan2(anchor_rot.as_matrix()[1, 0], anchor_rot.as_matrix()[0, 0])))
    side = mujoco.MjvCamera()
    side.azimuth, side.elevation, side.distance = yaw_deg - 105.0, -10.0, 2.25
    side.lookat[:] = [pedestal[0] * 0.4, pedestal[1] * 0.4, 0.85]

    detail = mujoco.MjvCamera()
    detail.azimuth, detail.elevation, detail.distance = yaw_deg - 125.0, -16.0, 0.82
    detail.lookat[:] = pedestal

    font_file = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    try:
        title_font = ImageFont.truetype(font_file, 24, index=2)
        small_font = ImageFont.truetype(font_file, 18, index=2)
    except OSError:
        title_font = ImageFont.load_default()
        small_font = ImageFont.load_default()

    ffmpeg = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * width}x{height + 96}",
        "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "fast",
        "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
    ]
    stride = max(1, round(1.0 / (fps * dt)))
    with mujoco.Renderer(model, height, width) as renderer, subprocess.Popen(
        ffmpeg, stdin=subprocess.PIPE
    ) as enc:
        for i in range(0, len(qpos_seq), stride):
            data.qpos[:] = qpos_seq[i]
            data.mocap_pos[mocap] = pedestal
            data.mocap_quat[mocap] = anchor_rot.as_quat(scalar_first=True)
            mujoco.mj_forward(model, data)
            canvas = Image.new("RGB", (2 * width, height + 96), (20, 28, 38))
            for col, cam in enumerate((side, detail)):
                renderer.update_scene(data, camera=cam)
                canvas.paste(Image.fromarray(renderer.render()), (col * width, 52))
            pen = ImageDraw.Draw(canvas)
            pen.text((20, 12), heading, font=title_font, fill="white")
            pen.text((width + 20, 12), "右手按压近景 · 全程软 PD 14.25/0.91", font=title_font, fill="white")
            t_s = rec["time_s"][i]
            step_n = rec["step"][i]
            yz_mm = rec["yz_err_mm"][i]
            travel_mm = rec["button_travel_mm"][i]
            est_f = rec["est_force_n"][i]
            pen.text(
                (20, height + 62),
                f"{t_s:5.2f} s   第 {step_n:3d} 帧   键面误差 {yz_mm:4.1f} mm",
                font=small_font,
                fill=(147, 220, 255),
            )
            pen.text(
                (width + 20, height + 62),
                f"键帽行程 {travel_mm:4.1f} mm   估算反力 {est_f:5.1f} N",
                font=small_font,
                fill=(147, 220, 255),
            )
            enc.stdin.write(canvas.tobytes())
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError("视频编码失败")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold-n", type=float, default=15.0)
    parser.add_argument("--video", action="store_true", help="同时导出方案 B 双视角 MuJoCo 视频")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    infer_fn = build_fast_policy_infer()

    c8_real_load = np.array([2.28, 1.18, 0.87, 0.49, 0.15, 0.10, 0.30], dtype=float)
    experiments = [
        ("A_high_pd", "high_pd", "cap", REAL_ROBOT_ARM_LOAD_NM, 0, None, False),
        ("B_soft_pd_orig", "soft_pd_orig", "cap", REAL_ROBOT_ARM_LOAD_NM, 0, None, False),
        ("C_partial_70_5", "partial_70_5", "cap", REAL_ROBOT_ARM_LOAD_NM, 0, None, False),
        ("D_scheme_b_cap", "scheme_b", "cap", REAL_ROBOT_ARM_LOAD_NM, 0, 2.0, args.video),
        ("D_scheme_b_wall", "scheme_b", "wall", REAL_ROBOT_ARM_LOAD_NM, 0, 2.0, False),
        ("D_scheme_b_air", "scheme_b", "air", REAL_ROBOT_ARM_LOAD_NM, 0, 2.0, False),
        ("D_scheme_b_heavy", "scheme_b", "cap", HEAVY_ABNORMAL_LOAD_NM, 0, 2.0, False),
        ("E_scheme_b_delay_c8", "scheme_b", "cap", c8_real_load, 1, 2.0, False),
    ]

    summaries = {}
    traces = {}
    video_extra = None

    for name, mode_kind, fixture, load, delay_t, wait_to, rec_vid in experiments:
        print(f"==> 运行 {name} (mode={mode_kind}, fixture={fixture}, delay={delay_t}t) ...", flush=True)
        summary, extra = run_case(
            name,
            mode_kind,
            fixture=fixture,
            threshold_n=args.threshold_n,
            arm_load_nm=load,
            arm_delay_ticks=delay_t,
            wait_timeout_s=wait_to,
            record_video_states=rec_vid,
            infer_fn=infer_fn,
        )
        summaries[name] = summary
        traces[name] = extra["records"]
        if rec_vid:
            video_extra = extra
        print(
            f"    状态={summary['status']} | 行程={summary['button_peak_travel_mm']} mm "
            f"| Y-Z中位误差={summary['push_yz_error_median_mm']} mm "
            f"| 停帧等待={summary['total_wait_s_non_slow']} s "
            f"| 力矩变化率RMS={summary['right_arm_torque_rate_rms_nm_s']} Nm/s "
            f"| 触发={summary['return_trigger']}",
            flush=True,
        )

    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plot_comparison(traces, summaries, RESULTS_DIR / "方案B_真机阻力闭环对比.png")
    print(f"对比图已保存：{RESULTS_DIR / '方案B_真机阻力闭环对比.png'}", flush=True)

    if args.video and video_extra is not None:
        mp4_path = RESULTS_DIR / "方案B_弹簧键帽_全身与右手近景.mp4"
        render_dual_video(video_extra, mp4_path, "方案 B 全身闭环仿真（真机等效阻力 + 15 N 反力收手）")
        print(f"双视角视频已保存：{mp4_path}", flush=True)


if __name__ == "__main__":
    main()
