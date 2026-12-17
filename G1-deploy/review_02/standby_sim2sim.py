"""仅在 MuJoCo 中复现指定固定站立包的交接与静态闭环。"""

import json
from collections import Counter
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
from onnx.reference import ReferenceEvaluator

from standing_handover import simulate as scene
from standing_handover_fixed import robot_standing as robot
from standing_handover_fixed.standing_sequence import (
    FIXED_STAND,
    FIXED_STAND_VERIFIED,
    MOVING_GYRO_SPEED,
    MOVING_JOINT_SPEED,
    RESTORE_STANCE_NS,
    STANDING_TILT_ERROR_DEG,
    StandingSequence,
)


def run(*, model_path=robot.DEFAULT_MODEL, pelvis_back_mm=40.0, diagnostics=None, foot_friction=None):
    # 复用仓库的物理场景构建与起始承托，替换为目标部署的模型、数据及控制类。
    with (
        patch.object(scene, "BUNDLE", robot.HERE / "assets/standing.npz"),
        patch.object(scene, "StandingPackage", robot.StandingPackage),
        patch.object(scene, "ReferenceEvaluator", side_effect=lambda _: ReferenceEvaluator(str(model_path))),
    ):
        package, controller, feet, data, original = scene.build_scene()
    model = controller.model
    step_seconds = model.opt.timestep
    ratio = round(package.dt / step_seconds)
    support = scene.LockedSupport(controller, data, feet, package)
    original[:, 0] = support.q
    original[:, 1] = 0
    original[:, 2:4] = np.column_stack((package.kp, package.kd))
    for _ in range(round(scene.LOCK_SECONDS / package.dt)):
        state = scene.joint_feedback(controller, data, original[:, 5])
        original[:, 4] += support.torque(data) - robot.predicted_torque(original, state)
        scene.drive_frame(package, controller, data, original)
    if foot_friction is not None:
        foot_geometries = sorted(controller.foot_geoms[0] | controller.foot_geoms[1])
        model.geom_friction[foot_geometries, 0] = foot_friction
        mujoco.mj_forward(model, data)

    def observe(*, stationary=False):
        motors = [SimpleNamespace(q=q, dq=dq, tau_est=tau, mode=mode)
                  for q, dq, tau, mode in scene.joint_feedback(controller, data, original[:, 5])]
        motors.extend(SimpleNamespace(mode=0) for _ in package.captured_extension)
        values = SimpleNamespace(
            mode_machine=package.captured_mode[0], mode_pr=package.captured_mode[1],
            motor_state=motors,
            imu_state=SimpleNamespace(quaternion=data.qpos[3:7].copy(),
                                      gyroscope=data.sensor(controller.gyro).data.copy()),
        )
        reading = SimpleNamespace(received_ns=monotonic_ns(), message=values)
        return package.validate_stationary(reading) if stationary else package.validate_state(reading)

    state, base = observe(stationary=True)
    with patch.object(robot, "PELVIS_BACK_SHIFT_M", pelvis_back_mm / 1000):
        plan = robot.StandingPlan(package, original, state, base)
    sequence = StandingSequence(plan)
    foot_start = data.site_xpos[feet, :2].copy()
    com_start = data.subtree_com[controller.anchor].copy()
    start = data.time
    initial_left_ankle = robot.NAMES.index("left_ankle_pitch_joint")
    wrench = np.zeros(6)
    target = original.copy()
    restore_from = None
    min_support = np.full(2, np.inf)
    max_support = np.zeros(2)
    foot_motion = np.zeros(2)
    peak_com_motion = peak_tilt = peak_joint_error = peak_torque = peak_motor_torque = 0.0
    ankle_error = 0.0
    ankle_q, ankle_target = [], []
    phases = []
    peak_metrics = Counter()
    stable_checks = Counter()
    longest_stable = 0.0
    restore_at = None
    reason = "达到仿真时间上限"
    steady = False
    if diagnostics is not None:
        diagnostics.start(controller, data, feet, sequence, state, base, original, pelvis_back_mm)

    def tick(state):
        nonlocal peak_com_motion, peak_tilt, peak_joint_error, peak_torque, peak_motor_torque, ankle_error
        package.validate_frame(target, state)
        torque = robot.predicted_torque(target, state)
        data.ctrl[controller.ctrl] = torque
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        forces = np.zeros(2)
        contacts = []
        for i, contact in enumerate(data.contact):
            a, b = contact.geom
            other = a if b in controller.ground_geoms else b if a in controller.ground_geoms else None
            if other is None:
                continue
            for side, geometries in enumerate(controller.foot_geoms):
                if other in geometries:
                    mujoco.mj_contactForce(model, data, i, wrench)
                    forces[side] += wrench[0]
                    if diagnostics is not None and wrench[0] > 1e-8:
                        contacts.append((side, i, wrench[:3].copy()))
                    break
            else:
                raise RuntimeError("双脚以外的部位接触地面")
        np.minimum(min_support, forces, out=min_support)
        np.maximum(max_support, forces, out=max_support)
        distance = np.linalg.norm(data.site_xpos[feet, :2] - foot_start, axis=1)
        np.maximum(foot_motion, distance, out=foot_motion)
        peak_com_motion = max(peak_com_motion, np.linalg.norm(data.subtree_com[controller.anchor, :2] - com_start[:2]))
        tilt = np.rad2deg(np.arccos(np.clip(robot.rotation(data.qpos[3:7])[2, 2], -1, 1)))
        peak_tilt = max(peak_tilt, tilt)
        error = np.abs(target[:, 0] - state[:, 0])
        peak_joint_error = max(peak_joint_error, error.max())
        peak_torque = max(peak_torque, np.abs(torque).max())
        peak_motor_torque = max(peak_motor_torque, np.abs(data.actuator_force[controller.ctrl]).max())
        ankle_error = max(ankle_error, error[initial_left_ankle])
        ankle_q.append(float(state[initial_left_ankle, 0]))
        ankle_target.append(float(target[initial_left_ankle, 0]))
        if diagnostics is not None:
            diagnostics.step(data, target, contacts, forces)

    try:
        tick(state)
        while data.time - start < 70:
            state, base, gyro = observe()
            now = round(data.time * 1e9)
            training_gains = plan.training_gains
            metrics = sequence.update(state, base, gyro, now)
            if not phases or phases[-1]["name"] != sequence.phase:
                phases.append(dict(name=sequence.phase, elapsed_s=data.time - start, metrics=metrics))
            if sequence.phase in (FIXED_STAND, FIXED_STAND_VERIFIED):
                for name, value in metrics.items():
                    peak_metrics[name] = max(peak_metrics[name], value)
                for (name, value), limit in zip(metrics.items(), (15, .4, 5, .3, 70), strict=True):
                    stable_checks[name] += int(value > limit)
                stable_checks["handover_gains"] += int(not training_gains)
                stable_checks["unsteady_tilt"] += int(metrics["tilt_error_deg"] > STANDING_TILT_ERROR_DEG)
                stable_checks["unsteady_speed"] += int(metrics["joint_speed_rad_s"] > MOVING_JOINT_SPEED
                                                       and metrics["gyro_rad_s"] > MOVING_GYRO_SPEED)
                if sequence.stable_since is not None:
                    longest_stable = max(longest_stable, (now - sequence.stable_since) / 1e9)
            if sequence.restore_started_ns is None:
                target = plan.command(sequence.step, state, base, gyro)
            else:
                if restore_from is None:
                    restore_from = target
                    restore_at = data.time - start
                progress = (now - sequence.restore_started_ns) / RESTORE_STANCE_NS
                target = plan.restore_command(restore_from, progress, state)
            for _ in range(ratio):
                state, _, _ = observe()
                tick(state)
            if sequence.phase == FIXED_STAND_VERIFIED:
                reason = "完成连续固定站立"
                steady = True
                break
            if restore_at is not None and data.time - start >= restore_at + 1:
                reason = "进入原关节指令恢复并观察一秒"
                break
    except (RuntimeError, AssertionError, ValueError) as error:
        reason = str(error)
    return dict(
        result=reason, passed_60s=steady, elapsed_s=data.time - start, phases=phases,
        longest_stable_s=longest_stable, fixed_stance_peak_metrics=dict(peak_metrics),
        fixed_stance_frames_over_limit=dict(stable_checks),
        step_s=step_seconds, policy_s=package.dt,
        robot_mass_kg=model.body_subtreemass[controller.anchor],
        min_foot_normal_force_n=min_support.tolist(), max_foot_normal_force_n=max_support.tolist(),
        foot_peak_horizontal_motion_mm=(1000 * foot_motion).tolist(),
        com_peak_horizontal_motion_mm=1000 * peak_com_motion, initial_com_height_m=com_start[2],
        max_pelvis_tilt_deg=peak_tilt, max_command_joint_error_rad=peak_joint_error,
        max_estimated_torque_nm=peak_torque, max_sim_actuator_torque_nm=peak_motor_torque,
        left_ankle_pitch=dict(
            max_error_rad=ankle_error, measured_rad=[min(ankle_q), max(ankle_q)],
            commanded_rad=[min(ankle_target), max(ankle_target)],
        ),
        standing_result=sequence.result,
    )


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False))
