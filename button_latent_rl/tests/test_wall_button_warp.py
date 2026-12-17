import unittest
import torch
import warp as wp
import yaml

from env.button_env_cfg import ButtonEnv, CONFIGS

from scripts.check_gate0 import physical_probe, valid_contact


class WallButtonTests(unittest.TestCase):
    def test_delayed_first_command_holds_the_reset_pose(self):
        wp.init()
        with (
            torch.no_grad(),
            torch.cuda.stream(wp.stream_to_torch(wp.get_stream("cuda:0"))),
        ):
            cfg = yaml.safe_load((CONFIGS / "train_curriculum.yaml").read_text())
            env = ButtonEnv(2, cfg, "cuda:0", mixed_starts=True)
            env.enter_level(3)
            env.delay[:] = torch.tensor([True, False], device=env.device)
            s = env.scene
            initial = s.data.ctrl[:, s.ctrl].clone()
            action = torch.zeros(2, 32, device=env.device)
            env.step(action)
            raw = env.decoder.decoder_last_joint_action.clone()
            target = s.offset + raw * s.scale - env.encoder_bias
            torch.testing.assert_close(s.data.ctrl[0, s.ctrl], initial[0])
            torch.testing.assert_close(s.data.ctrl[1, s.ctrl], target[1])
            env.reset(torch.tensor([1], device=env.device))
            env.delay[1] = True
            new_initial = s.data.ctrl[1, s.ctrl].clone()
            env.step(action)
            torch.testing.assert_close(s.data.ctrl[0, s.ctrl], target[0])
            torch.testing.assert_close(s.data.ctrl[1, s.ctrl], new_initial)

    def test_real_hand_wall_and_free_return(self):
        wp.init()
        with torch.cuda.stream(wp.stream_to_torch(wp.get_stream("cuda:0"))):
            readings = physical_probe()
        assert valid_contact(readings), readings
