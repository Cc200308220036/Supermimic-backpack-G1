"""Drive the native MuJoCo controller with a trained PyTorch motion actor."""

import json
from pathlib import Path

import numpy as np
import torch
from mjlab.utils.torch import configure_torch_backends
from supermimic.models import MultiEncoderAE
from supermimic.representations import GenCoordRepresentation
from supermimic.tasks.task_spec import TaskSpec, TasksCfg, VelocityTaskCfg, resolve_task_specs

from deploy.run_motion import MotionController
from training.fs2_capacity import read_checkpoint_metadata
from training.p4_config import ROOT


def controller_config(metadata, model, clips):
    """从训练记录与原生模型建立关节控制参数。"""
    cfg, layout = metadata["config"], metadata["layout"]
    control = json.loads((ROOT / cfg["control_manifest"]).read_text())
    names = [row["joint_name"] for row in control["joints"]]
    if names != layout["joint_names"]:
        raise ValueError("关节顺序与保存记录存在差异")
    soft_factor = metadata["env"]["scene"]["entities"]["robot"]["articulation"]["soft_joint_pos_limit_factor"]
    initial = model.key("init_state").qpos
    positions = []
    for row in control["joints"]:
        joint = model.joint(f'robot/{row["joint_name"]}')
        actuator = model.actuator(row["actuator_name"])
        if ((joint.qposadr.item(), joint.dofadr.item(), actuator.id) !=
                (row["qpos_index"], row["qvel_index"], row["actuator_ctrl_index"])
                or model.actuator_trnid[actuator.id, 0] != joint.id):
            raise ValueError(f"关节与驱动器对应关系存在差异：{row['joint_name']}")
        lower, upper = model.jnt_range[joint.id]
        center, extent = (lower + upper) / 2, (upper - lower) * soft_factor / 2
        row["soft_joint_limit_rad"] = [center - extent, center + extent]
        positions.append(float(initial[joint.qposadr.item()]))
    np.testing.assert_allclose(positions, layout["action_offset"], atol=2e-7, rtol=0.0)
    return {
        "layout": layout, "control": control, "encoder_bias_rad": [0.0] * len(names),
        "default_joint_position_rad": positions, "default_joint_velocity_rad_s": [0.0] * len(names),
        "termination": {name: metadata["env"]["terminations"][name]["params"]["threshold"]
                        for name in ("anchor_pos", "anchor_ori")},
        "protocol": {"seed": cfg["seed"], "protocol": "nominal-button-press",
                     "episode_limit_s": (max(clip["frames"] for clip in clips) + 1) * layout["policy_dt_s"],
                     "torque_saturation_fraction_of_limit": 0.99},
    }


class NativeMotionController(MotionController):
    @classmethod
    def from_checkpoint(cls, bundle, config, model, checkpoint, device):
        configure_torch_backends()
        checkpoint = Path(checkpoint).resolve(strict=True)
        if checkpoint.name == "actor.pt":
            checkpoint = checkpoint.parent
        saved = read_checkpoint_metadata(checkpoint)
        cfg, layout = saved["runner"], config["layout"]
        if saved["layout"] != layout or cfg["representation"] != "gencoord" or cfg["actor_obs"] != "proprio":
            raise ValueError("Native scene and checkpoint observation or action layout differ")
        if cfg["slot_mix"]["motion"] <= 0:
            raise ValueError("Native reference tracking requires the motion branch")

        action_dim = len(layout["joint_names"])
        default_pos = torch.tensor(config["default_joint_position_rad"], dtype=torch.float32, device=device)
        representation = GenCoordRepresentation(action_dim, default_pos)
        tasks = TasksCfg(velocity=VelocityTaskCfg(**cfg["tasks"]["velocity"]))
        actor = MultiEncoderAE(
            obs_dim=layout["sensor_dim"], action_dim=action_dim,
            task_specs=resolve_task_specs(tasks, representation, layout["env_goal_dim"], device),
            slot_mix=cfg["slot_mix"], latent_dim=cfg["latent_dim"], hidden_dims=cfg["actor_hidden_dims"],
            latent_bc_weight=cfg["latent_bc_weight"], history_length=layout["history_length"],
        )
        actor.load_state_dict(torch.load(checkpoint / "actor.pt", map_location="cpu", weights_only=True), strict=True)
        controller = cls(bundle, config, model, actor.to(device).eval())
        controller.device = torch.device(device)
        controller.checkpoint = checkpoint
        controller.velocity_coordinates = "body"
        saved_io = torch.load(checkpoint / "fixed_io.pt", map_location="cpu", weights_only=True)
        fixed = saved_io["inputs"]["actor"]
        received = controller._actions(fixed["history"], fixed["goal_motion"])
        expected = saved_io["outputs"]["actor"].numpy()
        np.testing.assert_allclose(received, expected, rtol=1e-5, atol=1e-6)
        # The native controller feeds one row at a time. Check the saved batch
        # at its original shape and measure the single-row result separately.
        singles = np.stack([controller.action(h.numpy(), g.numpy())
                            for h, g in zip(fixed["history"], fixed["goal_motion"], strict=True)])
        controller.parity = {
            "checkpoint": str(checkpoint / "actor.pt"), "samples": len(received),
            "action_shape": list(received.shape), "device": str(controller.device),
            "max_abs_error": float(np.abs(received - expected).max()),
            "single_row_vs_saved_batch_max_abs": float(np.abs(singles - expected).max()),
            "atol": 1e-6, "rtol": 1e-5,
        }
        controller.has_velocity = cfg["slot_mix"].get("velocity", 0.0) > 0
        if controller.has_velocity:
            velocity = controller._actions(fixed["history"], fixed["goal_velocity"], task="velocity")
            expected_velocity = saved_io["outputs"]["actor_velocity"].numpy()
            np.testing.assert_allclose(velocity, expected_velocity, rtol=1e-5, atol=1e-6)
            controller.parity["velocity_max_abs_error"] = float(np.abs(velocity - expected_velocity).max())
        return controller

    @classmethod
    def from_velocity_checkpoint(cls, bundle, config, model, checkpoint, device):
        """读取包含本体历史速度编码器的接续权重，复用当前 G1 场景。"""
        configure_torch_backends()
        checkpoint = Path(checkpoint).resolve(strict=True)
        if checkpoint.name == "actor.pt":
            checkpoint = checkpoint.parent
        if not (checkpoint / "metadata.json").is_file():
            return cls.from_checkpoint(bundle, config, model, checkpoint, device)
        metadata = json.loads((checkpoint / "metadata.json").read_text())
        cfg, layout = metadata["runner"], config["layout"]
        if (cfg["representation"], cfg["actor_obs"], cfg["history_length"]) != (
                "gencoord", "proprio", layout["history_length"]):
            raise ValueError("新权重的观测格式与当前场景存在差异")
        if metadata["velocity_coordinates"] != "heading_xy_world_yaw":
            raise ValueError("新权重的速度坐标格式需要进一步适配")
        if cfg["slot_mix"].get("velocity", 0) <= 0:
            raise ValueError("请选择包含速度编码器的权重")
        state = torch.load(checkpoint / "actor.pt", map_location="cpu", weights_only=True)
        if state["obs_normalizer._mean"].shape != (1, layout["sensor_dim"]):
            raise ValueError("新权重的单帧观测维度与当前场景存在差异")
        if state["goal_normalizers.velocity._mean"].shape != (1, 3):
            raise ValueError("新权重应使用三维速度指令")
        if any(not torch.isfinite(value).all() for value in state.values()):
            raise ValueError("新权重包含异常数值")
        tasks = [TaskSpec("motion", state["goal_normalizers.motion._mean"].shape[-1], None),
                 TaskSpec("velocity", 3, None)]
        actor = MultiEncoderAE(
            obs_dim=layout["sensor_dim"], action_dim=len(layout["joint_names"]),
            task_specs=tasks, slot_mix=cfg["slot_mix"], latent_dim=cfg["latent_dim"],
            hidden_dims=cfg["actor_hidden_dims"], latent_bc_weight=cfg["latent_bc_weight"],
            history_length=cfg["history_length"],
            velocity_history_encoder=cfg.get("velocity_history_encoder", False) or cfg.get("velocity_distillation", False),
            velocity_encoder_hidden_dims=tuple(cfg.get("velocity_encoder_hidden_dims") or (256, 256)),
        )
        actor.load_state_dict(state, strict=True)
        controller = cls(bundle, config, model, actor.to(device).eval())
        controller.device = torch.device(device)
        controller.checkpoint = checkpoint
        controller.velocity_coordinates = metadata["velocity_coordinates"]
        controller.has_velocity = True
        return controller

    @torch.inference_mode()
    def _actions(self, history, goal, *, task="motion"):
        history = torch.as_tensor(history, device=self.device, dtype=torch.float32)
        goal = torch.as_tensor(goal, device=self.device, dtype=torch.float32)
        return self.session.forward_task(task, history, goal).cpu().numpy()

    def action(self, history, goal):
        return self._actions(history[None], goal[None])[0]

    def velocity_action(self, history, command):
        """Run one body-frame (vx, vy, yaw rate) command through the velocity encoder."""
        if not self.has_velocity:
            raise ValueError("Checkpoint has no trained velocity branch")
        command = np.asarray(command, dtype=np.float32)
        if command.shape != (3,) or not np.isfinite(command).all():
            raise ValueError("Expected three finite velocity command values")
        return self._actions(history[None], command[None], task="velocity")[0]
