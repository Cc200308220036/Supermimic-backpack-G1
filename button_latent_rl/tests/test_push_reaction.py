import json
import unittest
import mujoco
import numpy as np
import yaml
from env.button_env_cfg import CONFIGS
from env.latent_decoder_action import ROOT, joint_rows
from env.task_state import Stage
from force_trigger.push_reaction import PushReaction, retract_reason
from force_trigger.torque_window import Interval, TorqueIntervals


class ForceTests(unittest.TestCase):
    def test_gate_and_fallback(self):
        cfg = yaml.safe_load((CONFIGS / "force_trigger.yaml").read_text())
        for stage in (Stage.APPROACH, Stage.RETRACT, Stage.SETTLE):
            self.assertIsNone(retract_reason(stage, 2.1, 16.0, 0.0, cfg))
        self.assertIsNone(retract_reason(Stage.PUSH, 0.4, 16.0, 0.0151, cfg))
        self.assertIsNone(retract_reason(Stage.PUSH, 0.4, 14.99, 0.015, cfg))
        self.assertEqual(retract_reason(Stage.PUSH, 0.4, 15.0, 0.015, cfg), "force")
        self.assertEqual(
            retract_reason(Stage.PUSH, 0.4, None, 0.10, cfg), "feedback_loss"
        )
        self.assertEqual(
            retract_reason(Stage.PUSH, 2.0, 0.0, 0.10, cfg), "push_timeout"
        )

    def test_recorded_torque_windows(self):
        p = next((ROOT / "Harness—button").glob("*七轴力矩*jsonl"))
        win = TorqueIntervals()
        total = 0
        with p.open() as f:
            next(f)
            for line in f:
                r = json.loads(line)
                samples = r["samples"]
                out = win.read(
                    r["received_ns"], samples[-1][1] if samples else win.source, samples
                )
                self.assertEqual(
                    (out.status, out.count), (r["sample_status"], r["unique_ticks"])
                )
                if out.mean is not None:
                    np.testing.assert_allclose(
                        out.mean, r["mean_tau_nm"], atol=1e-10, rtol=0
                    )
                total += 1
        self.assertGreater(total, 100)

    def test_replayed_capsule_and_force_axis(self):
        model = mujoco.MjModel.from_xml_path(
            str(ROOT / "checkpoint_test/wall_assets/g1_kinematics.xml")
        )
        names = [r["joint_name"] for r in joint_rows()]
        pos = [model.joint(n).qposadr.item() for n in names]
        vel = [model.joint(n).dofadr.item() for n in names]
        h = model.geom("right_hand_collision").id
        feet = [model.site(side + "_foot").id for side in ("left", "right")]
        e = PushReaction(model, pos, vel, h, feet, np.arange(22, 29))
        d = mujoco.MjData(model)
        n = np.array([0.8, 0.6, 0.0])
        zero = np.zeros(29)
        count = 0
        for p in sorted(
            (ROOT / "Harness—button/回放样例").glob("*/driven_joints.jsonl")
        ):
            for line in p.read_text().splitlines():
                r = json.loads(line)
                if "state" not in r:
                    continue
                q = np.array(r["state"])[:, 0]
                quat = np.array(r["quaternion_wxyz"])
                d.qpos[pos] = q
                d.qpos[3:7] = quat
                mujoco.mj_forward(model, d)
                axis = d.geom_xmat[h].reshape(3, 3)[:, 2]
                center = d.geom_xpos[h]
                radius, half = model.geom_size[h, :2]
                a, b = center - half * axis, center + half * axis
                expected = max(n @ a, n @ b) + radius - n @ d.site_xpos[feet].mean(0)
                # 在回放姿态上加已知法向力，检验雅可比方向与符号。
                tip = max(
                    (a, b),
                    key=lambda pt: np.linalg.norm(pt - d.xpos[model.geom_bodyid[h]]),
                )
                J = np.zeros((3, model.nv))
                mujoco.mj_jac(model, d, J, None, tip, model.geom_bodyid[h])
                tau = (d.qfrc_bias - d.qfrc_passive)[e.arm] + J[:, e.arm].T @ (6 * n)
                force = e.estimate(
                    q, zero, quat, zero[:3], Interval(0.02, tau, 4, "正常"), n
                )
                self.assertAlmostEqual(e.hand_front_x(n), expected, places=8)
                if force is not None:
                    self.assertAlmostEqual(force, 6.0, delta=0.1)
                count += 1
        self.assertGreater(count, 1000)
