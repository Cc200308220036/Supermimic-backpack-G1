"""导出带显式动作历史、相对朝向和平滑状态的单拍模型。"""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from tensordict import TensorDict
from env.latent_decoder_action import LatentDecoderAction, joint_rows
from env.arm_trajectory import ArmTrajectory
from env.ref_anchor import RefAnchor
from env.task_state import Stage
from models.button_policy import ButtonEncoder

INPUTS = ["history", "goal", "relative_rotation", "previous_smooth"]


class ButtonStep(nn.Module):
    def __init__(self, weights):
        super().__init__()
        saved = torch.load(weights, weights_only=True, map_location="cpu")
        self.iteration = saved["iteration"]
        self.timed_arms = bool(saved["config"].get("timed_arms"))
        self.whole_body_reference = bool(saved["config"].get("whole_body_reference"))
        self.calm_stand = bool(saved["config"].get("calm_stand"))
        self.ref_anchor = bool(saved["config"].get("ref_anchor"))
        obs = TensorDict(
            {"history": torch.zeros(1, 930), "goal": torch.zeros(1, 15)}, batch_size=[1]
        )
        self.actor = ButtonEncoder(obs, saved["config"]["init_noise_std"])
        self.actor.load_state_dict(saved["actor_state_dict"])
        if self.ref_anchor:
            self.action = LatentDecoderAction(
                1, "cpu", beta=0.25, alpha=0.55, residual_limit=1.6
            )
        elif self.calm_stand:
            self.action = LatentDecoderAction(
                1, "cpu", beta=0.45, alpha=0.65, residual_limit=1.5
            )
        else:
            self.action = LatentDecoderAction(1, "cpu")
        self.eval().requires_grad_(False)

    def forward(
        self,
        history,
        goal,
        relative_rotation,
        previous_smooth,
        drive_fraction=None,
        anchor_goal=None,
    ):
        a = self.action
        norm = a.obs_normalizer(history).flatten(1)
        residual = self.actor.mlp(torch.cat((self.actor.projection(norm), goal), 1))
        if drive_fraction is not None:
            residual = residual * drive_fraction
        smooth = previous_smooth.lerp(
            residual.clamp(-a.residual_limit, a.residual_limit), a.beta
        )
        if anchor_goal is not None:
            motor_goal = anchor_goal
        else:
            rot = relative_rotation[:, :, :2].reshape(-1, 6).repeat(1, 10)
            motor_goal = torch.cat((a.joint_goal.expand(rot.size(0), -1), rot), 1)
        stand = (
            a.motion_encoder(a.motion_normalizer(motor_goal))
            .tanh()
            .clamp(-0.98, 0.98)
            .atanh()
        )
        raw = a.decoder(torch.cat(((stand + a.alpha * smooth).tanh(), norm), 1))
        return raw, smooth


class Controller:
    def __init__(self, step):
        self.step = step
        self.arms = (
            ArmTrajectory(
                "cpu",
                step.whole_body_reference,
                calm_stand=step.calm_stand,
                ref_anchor=step.ref_anchor,
            )
            if step.timed_arms
            else None
        )
        self.anchor = RefAnchor("cpu") if step.ref_anchor else None
        self.offset = np.array([r["nominal_action_offset_rad"] for r in joint_rows()])
        self.scale = np.array([r["action_scale_rad"] for r in joint_rows()])

    def reset(self, sensor, rotation, idle_local=None, normal_local=None):
        self.previous_target = (sensor[6:35] + self.offset).copy()
        self.start_joints = torch.tensor(self.previous_target, dtype=torch.float32)[
            None
        ]
        self.arm_start = torch.tensor(self.previous_target[15:], dtype=torch.float32)[
            None
        ]
        if self.arms is not None:
            self.arm_integral = torch.zeros(1, 7)
            self.previous_center = None
            self.return_start = None
            self.idle = torch.as_tensor(idle_local, dtype=torch.float32)[None]
            self.normal = torch.as_tensor(normal_local, dtype=torch.float32)[None]
            self.start_yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        self.reference = rotation.copy()
        self.raw = np.zeros(29, np.float32)
        self.smooth = torch.zeros(1, 32)
        self.history = np.tile(np.r_[sensor, self.raw].astype(np.float32), (10, 1))

    @torch.no_grad()
    def act(self, sensor, goal, rotation, drive_fraction=None, anchor_goal=None):
        self.history[:-1] = self.history[1:]
        self.history[-1] = np.r_[sensor, self.raw]
        args = (self.history, goal, rotation.T @ self.reference)
        raw, self.smooth = self.step(
            *(torch.as_tensor(v, dtype=torch.float32).unsqueeze(0) for v in args),
            self.smooth,
            drive_fraction,
            anchor_goal,
        )
        self.raw = raw[0].numpy()
        return self.raw

    def joint_targets(self, sensor, goal, rotation, stage, age, geometry=None):
        anchor_goal = None
        if self.arms is not None:
            target = torch.tensor(goal[:3], dtype=torch.float32)[None]
            waypoint, phase = self.arms.sample(target, stage, age, self.arm_start)
            goal = goal.copy()
            if self.arms.calm_stand or self.arms.ref_anchor:
                goal[12] = float(phase.item())
            else:
                shift = self.arms.approach_offset(
                    target, stage, age, self.idle, self.normal
                )[0].numpy()
                delta = self.start_yaw - np.arctan2(rotation[1, 0], rotation[0, 0])
                c, s = np.cos(delta), np.sin(delta)
                goal[:3] += shift
                goal[3:6] += [
                    c * shift[0] - s * shift[1],
                    s * shift[0] + c * shift[1],
                    shift[2],
                ]
        if self.anchor is not None:
            rel_rot = torch.as_tensor(rotation.T @ self.reference, dtype=torch.float32)[
                None
            ]
            anchor_goal, _, _ = self.anchor.motion_goal(
                target, stage, age, rel_rot, self.start_joints
            )
            drive = self.anchor.drive_fraction(stage, phase)[:, None]
        else:
            drive = (
                None
                if self.arms is None
                else self.arms.drive_fraction(stage, phase, target)[:, None]
            )
        raw = self.act(sensor, goal, rotation, drive, anchor_goal)
        desired = self.offset + self.scale * raw
        if self.arms is None:
            return desired, None
        hand, jacobian, center, bias_torque = geometry
        velocity = (
            torch.zeros_like(center)
            if self.previous_center is None
            else (center - self.previous_center) / self.arms.dt
        )
        self.previous_center = center
        if stage.item() == Stage.RETRACT and age.item() == 0:
            self.return_start = hand
        path = self.arms.hand_target(
            target, stage, age, phase, self.idle, self.normal, self.return_start
        )
        command = self.arms.command(
            torch.as_tensor(desired)[None],
            torch.as_tensor(self.previous_target)[None],
            waypoint,
            target,
            stage,
            phase,
            path - hand,
            jacobian,
            self.arm_integral,
            velocity,
            bias_torque,
            target - hand,
            self.normal,
            torch.as_tensor(sensor[6:35] + self.offset)[None]
            if self.arms.whole_body
            else None,
        )
        self.previous_target = command[0].numpy()
        return self.previous_target, phase >= 1


def export(weights, output):
    import onnx
    from onnx.reference import ReferenceEvaluator

    model = ButtonStep(weights)
    generator = torch.Generator().manual_seed(2718)

    def rand(*s):
        return torch.randn(*s, generator=generator)

    inputs = (rand(1, 10, 93), rand(1, 15), torch.eye(3)[None], rand(1, 32))
    input_names = INPUTS
    if model.timed_arms:
        inputs += (torch.ones(1, 1),)
        input_names = [*INPUTS, "drive_fraction"]
    if model.ref_anchor:
        inputs += (rand(1, 640),)
        input_names = [*input_names, "anchor_goal"]
    torch.onnx.export(
        model,
        inputs,
        str(output),
        input_names=input_names,
        output_names=["raw", "smooth"],
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    graph = onnx.load(str(output))
    onnx.checker.check_model(graph)
    engine = ReferenceEvaluator(graph)
    scale = np.array([r["action_scale_rad"] for r in joint_rows()])
    max_raw = max_rad = max_smooth = 0.0
    for angle in (0.0, 0.12, -0.23):
        c, s = np.cos(angle), np.sin(angle)
        rot = torch.tensor([[[c, 0, s], [0, 1, 0], [-s, 0, c]]], dtype=torch.float32)
        x = (rand(1, 10, 93), rand(1, 15), rot, rand(1, 32))
        if model.timed_arms:
            x += (torch.tensor([[min(1.0, abs(angle) * 4)]]),)
        if model.ref_anchor:
            x += (rand(1, 640),)
        expected = model(*x)
        # 对照训练时的动作网络和解码器各自的真实入口。
        a = model.action
        a.history.copy_(x[0])
        a.smooth.copy_(x[3])
        a.decoder_last_joint_action.copy_(x[0][:, -1, 64:])
        a.history[:, 1:] = x[0][:, :-1].clone()
        obs = TensorDict(
            dict(history=a.obs_normalizer(x[0]).flatten(1), goal=x[1]), batch_size=[1]
        )
        residual = model.actor(obs)
        if model.timed_arms:
            residual = residual * x[4]
        original = a(
            x[0][:, -1, :64],
            residual,
            rot.transpose(1, 2),
            motor_goal=x[5] if model.ref_anchor else None,
        )
        torch.testing.assert_close(original, expected[0], rtol=1e-5, atol=1e-6)
        actual = engine.run(None, dict(zip(input_names, (v.numpy() for v in x))))
        err = abs(actual[0] - original.numpy())
        max_raw = max(max_raw, float(err.max()))
        max_rad = max(max_rad, float((err * scale).max()))
        max_smooth = max(max_smooth, float(abs(actual[1] - expected[1].numpy()).max()))
    if max_rad >= 1e-3 or max_smooth >= 1e-4:
        raise ValueError("导出模型逐拍输出偏差过大")
    result = dict(
        iteration=model.iteration,
        max_raw=max_raw,
        max_joint_rad=max_rad,
        max_smooth=max_smooth,
    )
    if model.timed_arms:
        result.update(arm_reference="configs/mid_high_arms.npz", inputs=input_names)
        if model.whole_body_reference:
            result["whole_body_reference"] = True
        if model.calm_stand:
            result["calm_stand"] = True
        if model.ref_anchor:
            result["ref_anchor"] = True
            result["anchor_asset"] = "configs/mid_high_anchor.npz"
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(export(args.weights, args.output))
