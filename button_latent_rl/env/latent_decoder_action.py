"""站立目标、潜变量残差及逐环境的 29 轴动作历史。"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from supermimic.models import MultiEncoderAE
from supermimic.representations import GenCoordRepresentation
from supermimic.tasks.task_spec import TasksCfg, resolve_task_specs

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "checkpoint_test/motion-10frames-round-084000/actor.pt"
STANDING = ROOT / "checkpoint_test/configs/standing_neutral.npz"
CONTROL = ROOT / "G1_work/configs/robot/g1_backpack_control_contract.json"


def joint_rows():
    return sorted(
        json.loads(CONTROL.read_text())["joints"], key=lambda row: row["action_index"]
    )


def standing_pose():
    with np.load(STANDING, allow_pickle=False) as data:
        if data["joint_names"].tolist() != [r["joint_name"] for r in joint_rows()]:
            raise ValueError("站姿关节顺序与动作顺序有差异")
        return data["joint_pos"], data["root_quat_w"]


def standing_goal():
    q, _ = standing_pose()
    # 站姿首拍的参考朝向和实测朝向相同，相对旋转为单位矩阵。
    joints = np.tile(np.r_[q, np.zeros_like(q)], 10)
    rotations = np.tile(np.eye(3)[:, :2].ravel(), 10)
    return torch.tensor(np.r_[joints, rotations], dtype=torch.float32)[None]


def load_actor():
    offset = torch.tensor([r["nominal_action_offset_rad"] for r in joint_rows()])
    specs = resolve_task_specs(TasksCfg(), GenCoordRepresentation(29, offset), 670)
    actor = MultiEncoderAE(
        93, 29, specs, {"motion": 1.0}, 32, (2048, 1024, 512, 256), 0.0, 10
    )
    actor.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return actor.eval().requires_grad_(False)


class LatentDecoderAction(nn.Module):
    def __init__(self, worlds, device, beta=0.65, alpha=1.0, residual_limit=3.0):
        super().__init__()
        actor = load_actor()
        self.obs_normalizer = actor.obs_normalizer
        self.decoder = actor.decoder
        self.motion_normalizer = actor.goal_normalizers["motion"]
        self.motion_encoder = actor.encoders["motion"]
        self.register_buffer("joint_goal", standing_goal()[:, :580].clone())
        self.register_buffer(
            "reference_rotation", torch.eye(3).repeat(worlds, 1, 1), persistent=False
        )
        self.register_buffer("history", torch.zeros(worlds, 10, 93), persistent=False)
        self.register_buffer(
            "decoder_last_joint_action", torch.zeros(worlds, 29), persistent=False
        )
        self.register_buffer("smooth", torch.zeros(worlds, 32), persistent=False)
        self.beta, self.alpha, self.residual_limit = beta, alpha, residual_limit
        self.to(device).eval()

    def train(self, mode=True):
        return super().train(False)

    def reset(self, sensor, pelvis_rotation, ids=slice(None)):
        """sensor 为选中环境当前的 64 维本体读数。"""
        self.reference_rotation[ids] = pelvis_rotation
        self.smooth[ids] = 0
        self.decoder_last_joint_action[ids] = 0
        frame = torch.cat((sensor, self.decoder_last_joint_action[ids]), -1)
        self.history[ids] = frame[:, None]

    def stand_logits(self, pelvis_rotation):
        if pelvis_rotation.shape != self.reference_rotation.shape:
            raise ValueError("每个环境需要一个骨盆朝向矩阵")
        relative = pelvis_rotation.transpose(1, 2) @ self.reference_rotation
        rotations = relative[:, :, :2].reshape(-1, 6).repeat(1, 10)
        goal = torch.cat(
            (self.joint_goal.expand(rotations.size(0), -1), rotations), dim=1
        )
        z = self.motion_encoder(self.motion_normalizer(goal)).tanh()
        return z.clamp(-0.98, 0.98).atanh()

    def decode(self, history, z):
        return self.decoder(
            torch.cat((z, self.obs_normalizer(history).flatten(1)), dim=1)
        )

    def current_history(self, sensor):
        frame = torch.cat((sensor, self.decoder_last_joint_action), -1)
        return torch.cat((self.history[:, 1:], frame[:, None]), dim=1)

    @torch.no_grad()
    def forward(self, sensor, residual, pelvis_rotation, motor_goal=None):
        if residual.shape != self.smooth.shape or sensor.shape != (
            self.history.size(0),
            64,
        ):
            raise ValueError("每个环境需要 64 维本体读数和 32 维残差")
        self.history.copy_(self.current_history(sensor))
        self.smooth.lerp_(
            residual.clamp(-self.residual_limit, self.residual_limit), self.beta
        )
        if motor_goal is None:
            anchor = self.stand_logits(pelvis_rotation)
        else:
            z0 = self.motion_encoder(self.motion_normalizer(motor_goal)).tanh()
            anchor = z0.clamp(-0.98, 0.98).atanh()
        z = (anchor + self.alpha * self.smooth).tanh()
        raw = self.decode(self.history, z)
        self.decoder_last_joint_action.copy_(raw)
        return raw
