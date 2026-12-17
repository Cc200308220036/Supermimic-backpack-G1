"""速度网络、十帧本体观测与 50 Hz 接管控制。"""

from pathlib import Path
from time import monotonic_ns

import numpy as np
import onnxruntime as ort

from .observe_robot import NAMES
from .remote_control import BUTTON_NAMES, MODEL_BUTTONS, STOP_BUTTON, RemoteStopped, VelocityCommand
from .robot_standing import limit_estimated_torque


class VelocityModel:
    def __init__(self, package, path):
        self.package = package
        self.path = Path(path).resolve()
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for nodes, name, shape in (
            (self.session.get_inputs(), "obs", [1, 933]),
            (self.session.get_outputs(), "actions", [1, 29]),
        ):
            if len(nodes) != 1 or (nodes[0].name, nodes[0].type, nodes[0].shape) != (
                name,
                "tensor(float)",
                shape,
            ):
                raise ValueError(f"模型 {name} 类型或形状有误")
        meta = self.session.get_modelmeta().custom_metadata_map
        expected = {
            "joint_names": ",".join(NAMES),
            "velocity_coordinates": "heading_xy_world_yaw",
            "observation_names": "projected_gravity,base_ang_vel,joint_pos,joint_vel,actions,command",
        }
        for key, value in expected.items():
            if key in meta and meta[key] != value:
                raise ValueError(f"模型 {key} 与部署定义冲突")
        self.obs = np.empty((1, 933), dtype=np.float32)
        self.windows = [
            self.obs[0, start:end].reshape(10, -1)
            for start, end in zip((0, 30, 60, 350, 640), (30, 60, 350, 640, 930))
        ]
        self.reset()

    def reset(self):
        self.inference_ms = 0.0
        self.initial = True
        self.last_action = np.zeros(29, dtype=np.float32)

    def action(self, state, base, gyro, command):
        fields = (-base[2], gyro, state[:, 0] - self.package.offset, state[:, 1], self.last_action)
        for window, value in zip(self.windows, fields):
            if self.initial:
                window[:] = value
            else:
                window[:-1] = window[1:]
                window[-1] = value
        self.initial = False
        self.obs[0, 930:] = command
        if not np.isfinite(self.obs).all():
            raise ValueError("模型输入包含异常数值")
        start = monotonic_ns()
        action = self.session.run(["actions"], {"obs": self.obs})[0][0]
        self.inference_ms = (monotonic_ns() - start) / 1e6
        if not np.isfinite(action).all():
            raise ValueError("模型动作包含异常数值")
        self.last_action = action.copy()
        return action

    def record_position_target(self, target):
        self.last_action = ((target - self.package.offset) / self.package.scale).astype(np.float32)


ZERO_BUTTONS = 1 | (1 << BUTTON_NAMES.index("Y"))
WALK_BUTTONS = 1 | (1 << BUTTON_NAMES.index("X"))


class VelocityControl:
    """首帧使能确认后建立。按键释放后接受下一次组合键。"""

    def __init__(self, model, hold, disable_strafe=False):
        self.model = model
        self.package = model.package
        self.start = hold.copy()
        self.previous = hold.copy()
        self.command = VelocityCommand(self.package.config, disable_strafe)
        self.phase = "HOLD"
        self.steps = 0
        self.armed = False
        self.stable_since = None
        model.reset()

    def step(self, state, base, gyro, stick, buttons, now):
        p = self.package
        if buttons is None or buttons & STOP_BUTTON:
            raise RemoteStopped("遥控器停止或读数丢失")
        edge = buttons if self.armed else 0
        if buttons == 0:
            self.armed = True
        elif buttons in (MODEL_BUTTONS, ZERO_BUTTONS, WALK_BUTTONS):
            self.armed = False
        if self.phase == "HOLD" and edge == MODEL_BUTTONS:
            self.phase = "HANDOVER"
        elif (self.phase == "ZERO_READY" and edge == ZERO_BUTTONS) or (
            self.phase == "WALK" and buttons == ZERO_BUTTONS
        ):
            self.phase = "ZERO_VEL_STAND"
            self.stable_since = None
        if self.phase == "ZERO_VEL_STAND":
            stable = np.linalg.norm(gyro) <= 0.5 and np.max(np.abs(state[:, 1])) <= 2
            if not stable:
                self.stable_since = None
            elif self.stable_since is None:
                self.stable_since = now
            elif now - self.stable_since >= 3_000_000_000 and edge == WALK_BUTTONS:
                self.phase = "WALK"
        cmd = self.command.update(stick, self.phase == "WALK", p.dt)
        if self.phase == "HOLD":
            p.validate_frame(self.start, state)
            return self.start.copy()
        action = self.model.action(state, base, gyro, cmd)
        frame = self.start.copy()
        target = p.offset + p.scale * action
        frame[:, 0], frame[:, 2], frame[:, 3] = target, p.kp, p.kd
        if self.phase == "HANDOVER":
            frame[:, 0] = np.clip(frame[:, 0], *p.soft_limits.T)
            self.steps += 1
            t = self.steps / p.transfer_steps
            frame = self.start + (frame - self.start) * (t * t * (3 - 2 * t))
            distance = p.config["handover_rate_rad_s"] * p.dt
            frame[:, 0] = np.clip(frame[:, 0], self.previous[:, 0] - distance, self.previous[:, 0] + distance)
        else:
            distance = p.config["walking_rate_rad_s"] * p.dt
            frame[:, 0] = np.clip(target, self.previous[:, 0] - distance, self.previous[:, 0] + distance)
            if np.any(abs(frame[:, 0] - state[:, 0]) > p.config["max_tracking_error_rad"]):
                raise RuntimeError("虚拟伺服目标跟踪误差超限")
            p.protect_position(frame, state)
        limit_estimated_torque(frame, state, p.torque_limits, p.config["torque_fraction"])
        p.validate_frame(frame, state)
        return frame

    def submitted(self, frame):
        self.previous = frame.copy()
        if self.phase == "HANDOVER":
            self.model.record_position_target(frame[:, 0])
            if self.steps == self.package.transfer_steps:
                self.phase = "ZERO_READY"
