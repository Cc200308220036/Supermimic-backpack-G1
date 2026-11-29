"""Drive the native MuJoCo controller with a trained PyTorch motion actor."""

from pathlib import Path

import numpy as np
import torch
from mjlab.utils.torch import configure_torch_backends
from supermimic.models import MultiEncoderAE
from supermimic.representations import GenCoordRepresentation
from supermimic.tasks.task_spec import TasksCfg, VelocityTaskCfg, resolve_task_specs

from deploy.run_motion import MotionController
from training.fs2_capacity import read_checkpoint_metadata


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
