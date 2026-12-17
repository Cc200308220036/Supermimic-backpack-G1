import unittest
import torch

from env.latent_decoder_action import LatentDecoderAction
from scripts.check_gate0 import decoder_errors


class LatentActionTests(unittest.TestCase):
    def test_motion_and_decoder(self):
        with torch.no_grad():
            errors = decoder_errors(torch.linspace(-0.4, 0.4, 64)[None])
        assert max(errors.values()) < 1e-6, errors

    def test_history_smoothing_and_partial_reset(self):
        action = LatentDecoderAction(2, "cpu").train()
        assert not action.obs_normalizer.training and not action.decoder.training
        assert all(not param.requires_grad for param in action.parameters())
        sensor = torch.linspace(-1.0, 1.0, 128).view(2, 64)
        rotation = torch.eye(3).repeat(2, 1, 1)
        action.reset(sensor, rotation)
        residual = torch.full((2, 32), 8.0)
        raw = action(sensor, residual, rotation)
        expected = (
            (action.stand_logits(rotation) + action.alpha * action.beta * 3.0)
            .tanh()
            .expand(2, -1)
        )
        torch.testing.assert_close(raw, action.decode(action.history, expected))
        action(sensor + 1.0, -residual, rotation)
        torch.testing.assert_close(action.history[:, -1, 64:], raw)
        torch.testing.assert_close(action.history[:, -1, :64], sensor + 1.0)
        torch.testing.assert_close(action.history[:, -2, :64], sensor)
        old = action.history[1].clone()
        heading = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
        before = action.stand_logits(rotation)
        action.reset(sensor[:1], heading, [0])
        after = action.stand_logits(rotation)
        self.assertFalse(torch.allclose(after[0], before[0]))
        torch.testing.assert_close(after[1], before[1])
        torch.testing.assert_close(
            action.stand_logits(torch.cat((heading, rotation[1:]))), before
        )
        torch.testing.assert_close(action.history[0, :, :64], sensor[0].expand(10, -1))
        assert action.history[0, :, 64:].count_nonzero() == 0
        assert (
            action.smooth[0].count_nonzero()
            == action.decoder_last_joint_action[0].count_nonzero()
            == 0
        )
        torch.testing.assert_close(action.history[1], old)
        with self.assertRaises(ValueError):
            action(sensor, raw, rotation)
