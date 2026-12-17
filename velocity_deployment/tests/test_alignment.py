import json
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from supermimic.models import MultiEncoderAE

from velocity_deployment.observe_robot import HERE
from velocity_deployment.robot_standing import VelocityPackage
from velocity_deployment.velocity import VelocityModel
from velocity_deployment.geometry import rotation


class Alignment(unittest.TestCase):
    def test_robot_parameters(self):
        data = json.loads(
            (HERE.parent / "checkpoint_test/configs/robot/g1_backpack_control_contract.json").read_text()
        )
        p = VelocityPackage()
        rows = data["joints"]
        with np.load(HERE / "assets/standing.npz") as bundle:
            np.testing.assert_array_equal(bundle["joint_names"], [row["joint_name"] for row in rows])
        for value, field in (
            (p.offset, "nominal_action_offset_rad"),
            (p.scale, "action_scale_rad"),
            (p.kp, "kp_nm_per_rad"),
            (p.kd, "kd_nm_s_per_rad"),
            (p.torque_limits, "torque_limit_nm"),
            (p.soft_limits, "soft_joint_limit_rad"),
        ):
            np.testing.assert_allclose(value, [row[field] for row in rows], atol=1e-6)
        self.assertEqual(p.dt, data["policy_dt_s"])

    def test_other_exports(self):
        root = HERE.parent / "G1_work/runs"
        for run, step in (
            ("velocity-from-scratch-20261206/velocity", "030000"),
            ("velocity-fullspeed-v2-20261210/stage2a-v2-relaxed-arms", "005000"),
        ):
            with self.subTest(run=run):
                paths = sorted((root / run).glob(f"logs/*/*/checkpoints/step-{step}/policy_velocity.onnx"))
                self.assertTrue(paths)
                p = VelocityPackage()
                model = VelocityModel(p, paths[-1])
                state = np.column_stack((p.offset, np.zeros(29)))
                self.assertEqual(model.action(state, np.eye(3), np.zeros(3), np.zeros(3)).shape, (29,))

    def test_pytorch_actor(self):
        for name in (
            "velocity-fullspeed-2b-step-001000",
            "velocity-unified-084000-omni-step-005000",
        ):
            with self.subTest(checkpoint=name):
                folder = HERE.parent / "checkpoint_test" / name
                cfg = json.loads((folder / "metadata.json").read_text())["runner"]
                weights = torch.load(folder / "actor.pt", weights_only=True, map_location="cpu")
                specs = [
                    SimpleNamespace(name=k, goal_dim=weights[f"goal_normalizers.{k}._mean"].shape[1])
                    for k in ("motion", "velocity")
                ]
                actor = MultiEncoderAE(
                    93,
                    29,
                    specs,
                    cfg["slot_mix"],
                    cfg["latent_dim"],
                    cfg["actor_hidden_dims"],
                    cfg["latent_bc_weight"],
                    10,
                    velocity_history_encoder=True,
                ).eval()
                actor.load_state_dict(weights)
                p = VelocityPackage()
                model = VelocityModel(p, folder / "policy_velocity.onnx")
                rng = np.random.default_rng(37)
                last = np.zeros(29)
                history = []
                maximum = 0.0
                with torch.inference_mode():
                    for i in range(40):
                        state = rng.normal(size=(29, 4))
                        state[:, 0] = p.offset + 0.1 * state[:, 0]
                        gyro, cmd = rng.normal(size=(2, 3)) * 0.2
                        base = rotation([1, *rng.normal(size=3) * 0.05])
                        sensor = np.r_[-base[2], gyro, state[:, 0] - p.offset, state[:, 1], last]
                        history = (history + [sensor])[-10:] if history else [sensor] * 10
                        result = model.action(state, base, gyro, cmd)
                        ref = actor.forward_task(
                            "velocity",
                            torch.tensor(np.asarray(history)[None], dtype=torch.float32),
                            torch.tensor(cmd[None], dtype=torch.float32),
                        ).numpy()[0]
                        maximum = max(maximum, float(abs(ref - result).max()))
                        last = result
                print(name, "40 帧 PyTorch 对齐最大绝对误差", maximum)
                self.assertLess(maximum, 1e-5)
