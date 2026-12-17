import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from env.latent_decoder_action import joint_rows
from env.reference_pose import ReferencePose
from env.task_state import Stage


class ReferencePoseTests(unittest.TestCase):
    def test_stage_progress_and_height(self):
        # 给两段相同端点、不同中间帧，同时检查按压到收手的对应关系。
        frames = np.linspace(0, 1, 101, dtype=np.float32)
        paths = np.stack((frames, frames**2))
        joints = np.zeros((2, 2, 101, 29), dtype=np.float32)
        joints[:] = paths[None, :, :, None]
        joints[1] += 1
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pose.npz"
            np.savez(
                path,
                joints=joints,
                targets=[[0, 0, -1], [0, 0, 1]],
                names=[r["joint_name"] for r in joint_rows()],
            )
            reference = ReferencePose(path, "cpu")
        stages = torch.tensor([Stage.APPROACH, Stage.PUSH, Stage.RETRACT, Stage.SETTLE])
        height = torch.tensor([0.0, 3.0, -2.0, 0.0])
        ones = torch.ones(4)
        q = reference.at(height, stages, ones, ones)
        torch.testing.assert_close(q[:, 0], torch.tensor([1.0, 2.0, 0.25, 0.5]))
        press = stages == Stage.PUSH
        self.assertTrue(
            (
                reference.adjustment(q, q, press)
                > reference.adjustment(q + 0.3, q, press)
            ).all()
        )
