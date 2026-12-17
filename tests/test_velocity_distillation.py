from types import SimpleNamespace

import torch
from tensordict import TensorDict

from supermimic.envs.world_model_env import sample_start
from supermimic.models import MultiEncoderAE
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.runners.exporter import _SingleEncoderOnnx
from supermimic.tasks.task_spec import TaskSpec, reference_velocity


def test_reference_velocity_rotates_each_frame_and_respects_clip_ends():
  half_turn = 2.0**-0.5
  motion = SimpleNamespace(
    motion_ends=torch.tensor([2, 4]),
    root_quat_w=torch.tensor([[1.0, 0, 0, 0], [half_turn, 0, 0, half_turn]] * 2),
    root_lin_vel_w=torch.tensor([[0.6, 0, 0], [0, 0.6, 0], [9.0, 0, 0], [0, 9.0, 0]]),
    root_ang_vel_w=torch.tensor([[1.0, 2.0, 0.3]] * 2 + [[0, 0, -0.5]] * 2),
  )
  expected = torch.tensor(
    [[0.6, 0, 0.3], [0.6, 0, 0.3], [9.0, 0, -0.5], [9.0, 0, -0.5]]
  )
  torch.testing.assert_close(reference_velocity(motion, torch.arange(4)), expected)


def test_velocity_uses_history_and_updates_only_its_encoder():
  specs = [TaskSpec(name, 3, lambda *args: None) for name in ("motion", "velocity")]
  actor = MultiEncoderAE(
    6,
    4,
    specs,
    {"motion": 0.5, "velocity": 0.5},
    4,
    (8,),
    0.0,
    10,
    velocity_distillation=True,
  )
  history = torch.randn(4, 10, 6, requires_grad=True)
  goal = torch.zeros(4, 3)
  obs = TensorDict(
    {"history": history, "goal_motion": goal, "goal_velocity": goal}, [4]
  )
  actions = actor(obs)
  velocity = list(actor.encoders["velocity"].parameters())
  motion = list(actor.encoders["motion"].parameters())
  decoder = list(actor.decoder.parameters())
  grads = torch.autograd.grad(
    actions[2:].square().sum(),
    [history, *velocity, *motion, *decoder],
    retain_graph=True,
  )
  assert grads[0][2:, :-1].count_nonzero() > 0
  assert all(g.count_nonzero() > 0 for g in grads[1 : 1 + len(velocity)])
  assert all(g.count_nonzero() == 0 for g in grads[1 + len(velocity) :])
  assert all(
    g.count_nonzero() > 0
    for g in torch.autograd.grad(actions[:2].square().sum(), decoder)
  )
  # The export wrapper must consume the same causal history in velocity mode.
  exported = _SingleEncoderOnnx(actor, "velocity", [6])
  torch.testing.assert_close(
    exported(torch.cat((history[2:].flatten(1), goal[2:]), -1)), actions[2:]
  )


def test_shared_decoder_receives_velocity_and_pose_gradients_when_enabled():
  specs = [TaskSpec(name, 3, lambda *args: None) for name in ("motion", "velocity")]
  actor = MultiEncoderAE(6, 4, specs, {"motion": 0.5, "velocity": 0.5}, 4, (8,), 0.0, 10,
                         velocity_history_encoder=True)
  actor.train_shared_decoder = True
  actor.arm_weight = actor.full_body_weight = 1.0
  actor.arm_angle = 1.0
  actor.arm_ids = torch.tensor([0, 1])
  actor.lower_body_ids = torch.tensor([2, 3])
  actor.arm_scale = actor.lower_body_scale = torch.ones(2)
  valid = torch.ones(4, dtype=torch.bool)
  obs = TensorDict({
    "history": torch.randn(4, 10, 6),
    "goal_motion": torch.randn(4, 3),
    "goal_velocity": torch.tensor([[0.3, 0.0, 0.0]] * 4),
    "arm_valid": valid,
    "align_reference": valid,
    "full_body_speed_match": valid,
  }, [4])
  actions = actor(obs)
  decoder = tuple(actor.decoder.parameters())
  motion = tuple(actor.encoders["motion"].parameters())
  for loss in (actions[2:].square().sum(), actor._arm_loss.sum(), actor._lower_body_loss.sum()):
    grads = torch.autograd.grad(loss, (*decoder, *motion), retain_graph=True, allow_unused=True)
    assert any(g is not None and g.count_nonzero() > 0 for g in grads[:len(decoder)])
    assert all(g is None or g.count_nonzero() == 0 for g in grads[len(decoder):])


def test_causal_starts_follow_task_indices_across_episode_boundaries():
  schema = {
    "actor_obs": FieldSpec(1),
    "terminated": FieldSpec(dtype=torch.bool),
    "truncated": FieldSpec(dtype=torch.bool),
  }
  replay = ReplayBuffer(schema, 12, 4)
  for step in range(4):
    replay.insert(
      TensorDict(
        {
          "actor_obs": (torch.arange(4) * 10 + step).float()[:, None],
          "terminated": torch.full((4,), step == 1),
          "truncated": torch.zeros(4, dtype=torch.bool),
        },
        [4],
      )
    )
  indices = torch.tensor([1, 0, 3, 2]).repeat(20)
  samples = sample_start(replay, 10, len(indices), indices)
  window = samples["sensor_window"][..., 0].long()
  torch.testing.assert_close(window // 10, indices[:, None].expand(-1, 10))
  torch.testing.assert_close(
    window >= indices[:, None] * 10 + 2, (window[:, -1:] % 10 >= 2).expand_as(window)
  )
