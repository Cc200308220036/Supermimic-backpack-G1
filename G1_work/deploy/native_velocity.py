"""原生 MuJoCo 的速度指令与连续物理控制。"""

from pathlib import Path

import mujoco
import numpy as np
from mjlab.scene import Scene

from deploy.native_actor import NativeMotionController, controller_config
from deploy.run_motion import Reference, rotation
from training.fs2_capacity import read_checkpoint_metadata
from training.p4_config import make_env_cfg


class VelocityCommand:
    """机身坐标指令：前后 -1～2 m/s，侧移 ±0.75 m/s，转向 ±1 rad/s。"""

    def __init__(self):
        self.target = np.zeros(3)
        self.current = np.zeros(3)

    def set_target(self, value):
        value = np.asarray(value, dtype=float)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError("速度指令应包含三个有限数值")
        self.target[:] = np.clip(value, [-1, -.75, -1], [2, .75, 1])
        speed = np.linalg.norm(self.target[:2])
        if speed > 2:
            self.target[:2] *= 2 / speed

    def key(self, key):
        changes = {"W": (0, .1), "S": (0, -.1), "A": (2, .1),
                   "D": (2, -.1), "Q": (1, .1), "E": (1, -.1)}
        if key == ord(" "):
            self.target[:] = 0
        elif key == ord("Z"):
            self.target[1:] = 0
        elif 0 <= key < 128 and chr(key) in changes:
            axis, delta = changes[chr(key)]
            value = self.target.copy()
            value[axis] += delta
            self.set_target(value)

    def advance(self, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("控制步长应为正数")
        delta = self.target[:2] - self.current[:2]
        distance = np.linalg.norm(delta)
        if distance:
            self.current[:2] += delta * min(1., dt / distance)
        self.current[2] += np.clip(self.target[2] - self.current[2], -1.5 * dt, 1.5 * dt)
        return self.current.copy()


class VelocitySession:
    def __init__(self, controller, reference, *alternates, start_with_compare=False, compare_labels=()):
        if any(other.model is not controller.model or other.layout != controller.layout for other in alternates):
            raise ValueError("切换权重应共用同一场景和观测布局")
        self.controllers = [controller, *alternates]
        if compare_labels and len(compare_labels) != len(alternates):
            raise ValueError("简称数量与对比权重数量不同")
        self.labels = ("", *compare_labels) if compare_labels else ("",) * len(self.controllers)
        self.active_index = len(alternates) if start_with_compare else 0
        self.controller = self.controllers[self.active_index]
        self.reference = reference
        self.model = controller.model
        self.dt = controller.layout["policy_dt_s"]
        self.torso = self.model.body("robot/torso_link").id
        self.reset()

    def reset(self):
        self.command = VelocityCommand()
        self.data = self.controller.reset(self.reference)
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)
        sensor = self.controller.sensor(self.data, rotation(self.data.qpos[3:7]), np.zeros(self.model.nu))
        self.history = np.repeat(sensor[None], self.controller.layout["history_length"], axis=0)
        self.paused = False
        self.failure = ""

    def key(self, key):
        if key == ord("B") and len(self.controllers) > 1:
            self.active_index = (self.active_index + 1) % len(self.controllers)
            self.controller = self.controllers[self.active_index]
            self.reset()
        elif key == ord("R"):
            self.reset()
        elif key == ord("P") and not self.failure:
            self.paused = not self.paused
        elif not self.failure:
            self.command.key(key)

    def step(self):
        if self.paused:
            return False
        c, data = self.controller, self.data
        action = c.velocity_action(self.history, self.command.advance(self.dt))
        if action.shape != (self.model.nu,) or not np.isfinite(action).all():
            self.failure = "动作数值异常"
        else:
            data.ctrl[c.ctrl] = c.offset + c.scale * action - c.bias
            for _ in range(c.layout["decimation"]):
                mujoco.mj_step(self.model, data)
            mujoco.mj_forward(self.model, data)
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                self.failure = "仿真状态数值异常"
            elif data.qpos[2] < .48 or data.xmat[self.torso, 8] < np.cos(np.pi / 4):
                self.failure = "姿态超出站立范围"
            else:
                self.history[:-1] = self.history[1:]
                self.history[-1] = c.sensor(data, rotation(data.qpos[3:7]), action)
        if self.failure:
            self.paused = True
            self.command.target[:] = 0
        return True

    @property
    def label(self):
        checkpoint = getattr(self.controller, "checkpoint", Path("当前权重"))
        label = self.labels[self.active_index]
        suffix = f"（{label}）" if label else ""
        return f"{self.active_index + 1}/{len(self.controllers)} · {checkpoint.name}{suffix}"

    @property
    def heading_coordinates(self):
        return getattr(self.controller, "velocity_coordinates", "body") == "heading_xy_world_yaw"

    def command_frame(self):
        base = rotation(self.data.qpos[3:7])
        if not self.heading_coordinates:
            return base
        yaw = np.arctan2(base[1, 0], base[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])

    def velocity(self):
        local = self.command_frame().T @ self.data.qvel[:3]
        angular = self.data.qvel[5]
        if self.heading_coordinates:
            angular = (rotation(self.data.qpos[3:7]) @ self.data.qvel[3:6])[2]
        return np.r_[local[:2], angular]


def load_session(checkpoint, reference_path=None, device="cuda:0", compare_checkpoint=None, *,
                 start_with_compare=False, compare_labels=()):
    checkpoint = Path(checkpoint).resolve(strict=True)
    if checkpoint.name == "actor.pt":
        checkpoint = checkpoint.parent
    metadata = read_checkpoint_metadata(checkpoint)
    if metadata["runner"]["slot_mix"].get("velocity", 0) <= 0:
        raise ValueError("请选择带速度编码器的权重")
    if reference_path is None:
        reference_path = checkpoint.parents[2] / "evaluation/static-hold/reference.npz"
    reference_path = Path(reference_path).resolve(strict=True)
    with np.load(reference_path, allow_pickle=False) as motion:
        frames = len(motion["root_pos_w"])
        if not frames or motion["joint_pos"].shape != (frames, len(metadata["layout"]["joint_names"])):
            raise ValueError("初始站姿的帧数或关节数量存在差异")
    clip = {"file": str(reference_path), "path": str(reference_path), "frames": frames, "fps": 50}
    cfg = make_env_cfg(metadata["config"], [clip])
    model = Scene(cfg.scene, "cpu").compile()
    cfg.sim.mujoco.apply(model)
    if (model.nq, model.nv, model.nu) != (36, 35, 29):
        raise ValueError("请选择 29 关节的背包 G1 模型")
    if not np.isclose(model.opt.timestep * metadata["layout"]["decimation"],
                      metadata["layout"]["policy_dt_s"]):
        raise ValueError("物理步长与控制周期存在差异")
    for i in range(model.ngeom):
        if model.geom(i).name.startswith(("robot/left_foot", "robot/right_foot")):
            model.geom_friction[i, 0] = 1.
    config = controller_config(metadata, model, [clip])
    controller = NativeMotionController.from_checkpoint(checkpoint, config, model, checkpoint, device)
    reference = Reference(checkpoint, clip, metadata["layout"])
    if (reference.pose.shape[1] != model.nq or not np.isfinite(reference.joints).all()
            or not np.allclose(np.linalg.norm(reference.pose[:, 3:7], axis=1), 1., atol=1e-4)):
        raise ValueError("初始站姿的姿态数据存在差异")
    paths = (compare_checkpoint,) if isinstance(compare_checkpoint, (str, Path)) else compare_checkpoint or ()
    alternates = [NativeMotionController.from_velocity_checkpoint(checkpoint, config, model, path, device)
                  for path in paths]
    return VelocitySession(controller, reference, *alternates, start_with_compare=start_with_compare,
                           compare_labels=compare_labels)
