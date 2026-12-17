"""共用预训练本体归一化，任务输入保持独立，价值模型额外读取物理量。"""

import math
import torch
from torch import nn
from rsl_rl.models import MLPModel


class ButtonEncoder(MLPModel):
    def __init__(self, obs, initial_std):
        super().__init__(
            obs,
            {"actor": ["history", "goal"]},
            "actor",
            32,
            hidden_dims=(256, 256, 128),
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": initial_std,
                "std_type": "log",
                "std_range": (0.03, 1e6),
            },
        )
        self.projection = nn.Sequential(
            nn.Linear(930, 256), nn.LayerNorm(256), nn.ELU()
        )
        with torch.no_grad():
            self.mlp[-1].weight.mul_(0.01)
            self.mlp[-1].bias.zero_()

    @torch.no_grad()
    def limit_exploration(self, upper_std):
        """直接约束已保存的对数标准差；重载后采样分布与训练一致。"""
        self.distribution.log_std_param.clamp_(max=math.log(upper_std))

    def _get_latent_dim(self):
        return 271

    def get_latent(self, obs, masks=None, hidden_state=None):
        return torch.cat((self.projection(obs["history"]), obs["goal"]), -1)


def value_model(obs):
    return MLPModel(
        obs,
        {"critic": ["history", "goal", "physics"]},
        "critic",
        1,
        hidden_dims=(512, 256, 128),
    )
