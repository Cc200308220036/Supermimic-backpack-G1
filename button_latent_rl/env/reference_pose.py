"""按键高和手部进度对齐原参考动作，仅在训练与评测时使用。"""

import numpy as np
import torch

from .latent_decoder_action import joint_rows
from .task_state import Stage


class ReferencePose:
    def __init__(self, path, device):
        with np.load(path, allow_pickle=False) as data:
            names = [r["joint_name"] for r in joint_rows()]
            np.testing.assert_array_equal(data["names"], names)
            joints = data["joints"]
            heights = data["targets"][:, 2]
            if (
                joints.shape != (len(heights), 2, 101, 29)
                or len(heights) < 2
                or not np.isfinite(heights).all()
                or not np.isfinite(joints).all()
                or not np.all(np.diff(heights) > 0)
            ):
                raise ValueError("按键参考的高度或关节数据有误")
            self.heights = torch.as_tensor(heights, device=device, dtype=torch.float)
            self.joints = torch.as_tensor(joints, device=device, dtype=torch.float)

    def at(self, height, stage, pre_distance, idle_distance):
        # 到预按点时完成伸手段，按住时停在标定帧，回站时回到末帧。
        progress = idle_distance / (idle_distance + pre_distance).clamp_min(1e-6)
        progress = torch.where(stage == Stage.PUSH, 1.0, progress)
        progress = torch.where(stage == Stage.SETTLE, 0.0, progress)
        frame = progress.clamp(0, 1) * 100
        index = frame.long().clamp(max=99)
        fraction = (frame - index)[:, None]
        returning = (stage >= Stage.RETRACT).long()
        hi = torch.searchsorted(self.heights, height.contiguous()).clamp(
            1, len(self.heights) - 1
        )
        lo = hi - 1
        blend = (
            (height - self.heights[lo]) / (self.heights[hi] - self.heights[lo])
        ).clamp(0, 1)

        def sample(level):
            return self.joints[level, returning, index].lerp(
                self.joints[level, returning, index + 1], fraction
            )

        return sample(lo).lerp(sample(hi), blend[:, None])

    def adjustment(self, q, target, trigger):
        error = (q - target).square()
        # 每组求均值以保留腰部和左臂的影响；右臂仍需随横向键位调整。
        body = (
            error[:, :12].mean(1)
            + error[:, 12:15].mean(1)
            + error[:, 15:22].mean(1)
            + 0.35 * error[:, 22:].mean(1)
        )
        result = -0.02 * 28 * body + trigger.float() * 10 * (-4 * body).exp()
        # 深蹲时单独比较双膝，避免屈膝偏差被其余腿轴平均掉。
        knees = [3, 9]
        depth = ((target[:, knees].mean(1) - 0.8) / 1.2).clamp(0, 1)
        knee_gap = (target[:, knees] - q[:, knees]).abs().mean(1)
        return result + depth * (
            -0.02 * 24 * knee_gap
            + trigger.float() * 15 * (1 - knee_gap.clamp(max=2) / 2)
        )
