"""将实测姿态转换成 SuperMimic 站立目标和连续的电机指令。"""

import json
from pathlib import Path
from time import monotonic_ns

import numpy as np

from .control import StandingHandover, StandingReference, smoothstep
from .geometry import FootGeometry, fade_rotation_alignment, rotation, yaw_align
from .observe_robot import HERE, NAMES, command_values, extension_values, state_values


MAX_AGE_NS = 40_000_000
DRIVE_DT = 0.002
TORQUE_LIMIT_FRACTION = 0.8
STANDING_SUPPORT_FRACTION = 0.2
WAIST_TILT_JOINTS = [NAMES.index(f"waist_{axis}_joint") for axis in ("roll", "pitch")]
ANKLE_PITCH_JOINTS = [
    NAMES.index(f"{side}_ankle_pitch_joint") for side in ("left", "right")
]
PELVIS_PITCH_GAIN = 2.0
PELVIS_PITCH_DAMPING_S = 0.1
ANKLE_PITCH_CORRECTION_LIMIT = 0.14
DEFAULT_MODEL = (
    HERE.parent / "checkpoint_test/motion-10frames-round-076000/policy_motion.onnx"
)


def status_is_locked(status):
    return (
        status["mode_code"] == status["fsm_code"] == 0
        and status["fsm"] == 4
        and bool((status["mode"] or {}).get("name"))
    )


def interpolate_command(original, target, ratio):
    q, dq, old_kp, old_kd, tau, mode = original.T
    if ratio == 0:
        return original.copy()
    if ratio == 1:
        return target.copy()
    target_q, target_dq, kp, kd, target_tau, _ = target.T
    old = 1.0 - ratio
    out_kp = old * old_kp + ratio * kp
    out_kd = old * old_kd + ratio * kd
    out_q = np.divide(
        old * old_kp * q + ratio * kp * target_q, out_kp, out=q.copy(), where=out_kp > 0
    )
    out_dq = np.divide(
        old * old_kd * dq + ratio * kd * target_dq,
        out_kd,
        out=dq.copy(),
        where=out_kd > 0,
    )
    out_tau = old * tau + ratio * target_tau
    return np.column_stack((out_q, out_dq, out_kp, out_kd, out_tau, mode))


def predicted_torque(frame, state):
    q, dq, kp, kd, tau = frame[:, :5].T
    return kp * (q - state[:, 0]) + kd * (dq - state[:, 1]) + tau


def limit_estimated_torque(command, state, limits):
    torque = predicted_torque(command, state)
    lower, upper = limits.T
    allowed = TORQUE_LIMIT_FRACTION * np.where(torque < 0, -lower, upper)
    magnitude = np.abs(torque)
    saturated = magnitude > allowed
    scale = allowed[saturated] / magnitude[saturated]
    command[saturated, 2:5] *= scale[:, None]


class StandingRangeError(RuntimeError):
    def __init__(self, violations, received_ns, state, quaternion, gyro):
        super().__init__("关节状态或骨盆姿态超出站立范围，" + "，".join(violations))
        self.feedback = {
            "violations": violations,
            "received_ns": received_ns,
            "state": state,
            "quaternion_wxyz": quaternion,
            "gyro_rad_s": gyro,
        }


class StandingPackage:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["joint_names"], NAMES)
            self.layout = json.loads(data["layout"].item())
            self.dt = self.layout["policy_dt_s"]
            self.captured_rotation = rotation(data["captured_quat"])
            self.captured_extension = data["captured_extension"]
            self.captured_mode = data["captured_mode"]
            self.reference = StandingReference(
                data["reference_q"], data["reference_dq"], data["reference_rotation"]
            )
            self.reference_name = data["reference_name"].item() if "reference_name" in data else "standing_neutral.npz"
            self.reference_motion_start_step = (
                int(data["reference_motion_start_step"].item()) if "reference_motion_start_step" in data else None
            )
            self.transfer_steps = data["transfer_steps"].item()
            self.soft_limits, self.hard_limits = (
                data["soft_limits"],
                data["joint_limits"],
            )
            self.kp, self.kd, self.torque_limits = (
                data["kp"],
                data["kd"],
                data["torque_limits"],
            )
            self.geometry = FootGeometry(data)

    def load_model(self, model_path=DEFAULT_MODEL):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            str(Path(model_path)),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.session.run(
            ["actions"],
            {
                "history": np.zeros(
                    (1, self.layout["history_length"], self.layout["sensor_dim"]),
                    dtype=np.float32,
                ),
                "goal": np.zeros((1, self.layout["actor_goal_dim"]), dtype=np.float32),
            },
        )

    def infer(self, history, goal):
        return self.session.run(["actions"], {"history": history, "goal": goal})[0][0]

    def validate_state(self, reading, *, require_enabled=True):
        if reading is None or monotonic_ns() - reading.freshness_ns > MAX_AGE_NS:
            raise RuntimeError("G1 反馈超过 40 毫秒未更新")
        message = reading.message
        np.testing.assert_array_equal(
            [message.mode_machine, message.mode_pr], self.captured_mode
        )
        state = state_values(message)
        if any(motor.mode for motor in message.motor_state[len(NAMES) :]):
            raise RuntimeError("站立期间扩展槽报告了已启用电机")
        quat, gyro = (
            np.array(message.imu_state.quaternion),
            np.array(message.imu_state.gyroscope),
        )
        if (
            not np.isfinite(state).all()
            or not np.isfinite(gyro).all()
            or not 0.95 < np.linalg.norm(quat) < 1.05
        ):
            raise RuntimeError("G1 关节或惯性测量读数无效")
        base = rotation(quat)
        violations = self.feedback_range_violations(state, base, gyro, require_enabled=require_enabled)
        if violations:
            raise StandingRangeError(violations, reading.received_ns, state, quat, gyro)
        return state, base, gyro

    def feedback_range_violations(self, state, base, gyro, *, require_enabled=True):
        """检查站立反馈范围，供实机和仿真复用。"""
        q, dq, _, mode = state.T
        min_q, max_q = self.hard_limits.T
        max_joint_speed = 3.0
        max_gyro_speed = 2.0
        max_tilt = 12.0
        disabled = require_enabled & (mode != 1)
        position_outside = (q < min_q) | (q > max_q)
        joint_too_fast = np.abs(dq) > max_joint_speed
        gyro_speed = np.linalg.norm(gyro)
        tilt_outside = base[2, 2] < np.cos(np.deg2rad(max_tilt))
        if (
            disabled.any()
            or position_outside.any()
            or joint_too_fast.any()
            or gyro_speed > max_gyro_speed
            or tilt_outside
        ):
            violations = [
                f"{NAMES[i]} 启用状态为 {mode[i]:g}，期望为 1"
                for i in np.flatnonzero(disabled)
            ]
            violations.extend(
                f"{NAMES[i]} 位置 {q[i]:.4f} 弧度，允许范围 [{min_q[i]:.4f}, {max_q[i]:.4f}]"
                for i in np.flatnonzero(position_outside)
            )
            violations.extend(
                f"{NAMES[i]} 速度 {dq[i]:.3f} 弧度/秒，绝对值上限 {max_joint_speed:g}"
                for i in np.flatnonzero(joint_too_fast)
            )
            if gyro_speed > max_gyro_speed:
                violations.append(
                    f"骨盆角速度 {gyro_speed:.3f} 弧度/秒，上限 {max_gyro_speed:g}"
                )
            if tilt_outside:
                tilt = np.rad2deg(np.arccos(np.clip(base[2, 2], -1.0, 1.0)))
                violations.append(f"骨盆倾角 {tilt:.2f} 度，上限 {max_tilt:g} 度")
            return violations
        return []

    def validate_stationary(self, state_reading, *, require_enabled=True):
        state, base, gyro = self.validate_state(
            state_reading, require_enabled=require_enabled
        )
        if np.max(np.abs(state[:, 1])) > 0.15 or np.linalg.norm(gyro) > 0.15:
            raise RuntimeError("关节或机身还在移动")
        return state, base

    def validate_takeover_start(self, state_reading, source, publishers):
        if source is None or monotonic_ns() - source.received_ns > MAX_AGE_NS:
            raise RuntimeError("缺少新鲜的官方站立指令")
        active = [
            writer
            for writer, updated in publishers.items()
            if monotonic_ns() - updated < MAX_AGE_NS
        ]
        if source.handle == 0 or active != [source.handle]:
            raise RuntimeError("接管前应只有一个可识别的电机指令发布者")
        state, base = self.validate_stationary(state_reading)
        message = source.message
        np.testing.assert_array_equal(
            [message.mode_machine, message.mode_pr], self.captured_mode
        )
        commands = command_values(message)
        if np.any(commands[:, 2:4] < 0) or np.any(commands[:, 5] != 1):
            raise RuntimeError("官方站立指令的增益或电机启用字段无效")
        np.testing.assert_allclose(
            extension_values(message), self.captured_extension, atol=1e-6, rtol=0
        )
        self.validate_frame(commands, state)
        return commands, state, base

    def torque_outside(self, frame, state):
        torque = predicted_torque(frame, state)
        return np.any(torque < self.torque_limits[:, 0]) or np.any(
            torque > self.torque_limits[:, 1]
        )

    def validate_frame(self, frame, state):
        if (
            not np.isfinite(frame).all()
            or np.any(frame[:, 0] < self.soft_limits[:, 0])
            or np.any(frame[:, 0] > self.soft_limits[:, 1])
            or self.torque_outside(frame, state)
        ):
            raise RuntimeError("电机目标超出站立关节位置或估算力矩范围")


class StandingPlan:
    def __init__(self, package, commands, state, base):
        self.package = package
        self.original = commands
        self.control = StandingHandover(
            package.layout, package.soft_limits, commands[:, 0], package.transfer_steps
        )
        self.hold_steps = 2 * package.transfer_steps
        self.reference = StandingReference(
            state[None, :, 0].copy(), np.zeros_like(state[None, :, 0]), base[None].copy()
        )
        self.anchor, _ = package.geometry.separation(state[:, 0], base)
        self.support_command = commands.copy()
        self.support_command[:, 2] = np.minimum(commands[:, 2], package.kp)
        self.support_command[WAIST_TILT_JOINTS, 2] = commands[WAIST_TILT_JOINTS, 2]
        self.support_command[:, 3] = np.maximum(commands[:, 3], package.kd)
        self.support_command[:, 4] = predicted_torque(commands, state)
        self.model_command = np.zeros_like(commands)
        self.model_command[:, 2] = package.kp
        self.model_command[:, 3] = package.kd
        self.model_command[:, 5] = commands[:, 5]

    def start_transition(self):
        package = self.package
        source = package.reference
        initial_q = self.reference.q[0]
        initial_rotation = self.reference.rotation[0]
        align = yaw_align(package.captured_rotation, initial_rotation)
        first_motion = package.reference_motion_start_step
        if first_motion is None:
            first_motion = package.transfer_steps + self.control.goal_offsets[-1]
        frame = np.arange(first_motion, len(source.q))
        motion_steps = len(frame) - 1
        if motion_steps <= 0:
            raise ValueError("站姿参考缺少换姿帧")
        progress = (frame - first_motion) / motion_steps
        blend = smoothstep(progress)
        fade_rate = 30 * progress**2 * (1 - progress) ** 2 / (motion_steps * package.dt)
        joint_offset = initial_q - source.q[first_motion]
        q = source.q[frame] + (1 - blend[:, None]) * joint_offset
        dq = source.dq[frame] - fade_rate[:, None] * joint_offset
        dq[0] = 0
        self.reference = StandingReference(
            q, dq,
            fade_rotation_alignment(align @ source.rotation[frame], initial_rotation, blend),
        )

    def reference_frame(self, step):
        return max(0, step - self.hold_steps)

    def _limit_position(self, command):
        previous = self.control.previous_command
        step = self.control.max_step
        command[:, 0] = np.clip(command[:, 0], previous - step, previous + step)
        self.control.previous_command = command[:, 0].copy()
        return command

    def command(self, step, state, base, gyro, *, infer=None, foot_kinematics=None):
        controller, package = self.control, self.package
        controller.observe(state[:, 0], state[:, 1], base, gyro)
        correction = package.geometry.correction(
            self.anchor, state[:, 0], base, foot_kinematics=foot_kinematics
        )
        if infer is None:
            infer = package.infer
        frame = self.reference_frame(step)
        target = controller.model_target(self.reference, frame, base, correction, infer)
        ratio = smoothstep(step / package.transfer_steps)
        reference_step = min(frame, len(self.reference.q) - 1)
        self.model_command[:, 0] = np.clip(target, *package.soft_limits.T)
        self.support_command[:, 0] = np.clip(
            self.reference.q[reference_step], *package.soft_limits.T
        )
        self.support_command[:, 1] = self.reference.dq[reference_step]
        active = interpolate_command(
            self.support_command, self.model_command, 1 - STANDING_SUPPORT_FRACTION
        )
        # 保留实测起点的腰部支撑力矩，位置项随换姿参考修正俯仰和侧倾。
        active[WAIST_TILT_JOINTS, 4] = self.support_command[WAIST_TILT_JOINTS, 4]
        command = interpolate_command(self.original, active, ratio)
        # 其余关节交接后，再逐步交接腰部侧倾和俯仰。
        waist_ratio = smoothstep((step - package.transfer_steps) / package.transfer_steps)
        command[WAIST_TILT_JOINTS] = interpolate_command(
            self.original[WAIST_TILT_JOINTS], active[WAIST_TILT_JOINTS], waist_ratio
        )
        reference_base = self.reference.rotation[reference_step]
        pitch_error = np.arctan2(-base[2, 0], base[2, 2]) - np.arctan2(
            -reference_base[2, 0], reference_base[2, 2]
        )
        # 双脚承重时，两踝同向修正可抵消骨盆的前后偏摆。
        ankle_pitch = np.clip(
            PELVIS_PITCH_GAIN * (pitch_error + PELVIS_PITCH_DAMPING_S * gyro[1]),
            -ANKLE_PITCH_CORRECTION_LIMIT,
            ANKLE_PITCH_CORRECTION_LIMIT,
        )
        command[ANKLE_PITCH_JOINTS, 0] = np.clip(
            command[ANKLE_PITCH_JOINTS, 0] + waist_ratio * ankle_pitch,
            *package.soft_limits[ANKLE_PITCH_JOINTS].T,
        )
        self._limit_position(command)
        if waist_ratio > 0:
            waist = command[WAIST_TILT_JOINTS]
            limit_estimated_torque(
                waist,
                state[WAIST_TILT_JOINTS],
                package.torque_limits[WAIST_TILT_JOINTS],
            )
            command[WAIST_TILT_JOINTS] = waist
        return command

    def restore_command(self, starting_frame, progress, state):
        command = self._limit_position(
            interpolate_command(starting_frame, self.original, smoothstep(progress))
        )
        if progress > 0:
            limit_estimated_torque(command, state, self.package.torque_limits)
        return command
