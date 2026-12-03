import json
from types import SimpleNamespace

import torch
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from tensordict import TensorDict

from supermimic.envs.velocity_world_model_env import VelocityWorldModelEnv
from supermimic.learners.velocity_values import VelocityActorCritic
from supermimic.models import MultiEncoderAE
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.representations import goal_window_indices
from supermimic.runners.exporter import _SingleEncoderOnnx
from supermimic.tasks.task_spec import TaskSpec, reference_velocity
from supermimic.tasks.velocity import (
  EXTERNAL,
  REFERENCE,
  VelocityMotionCommand,
  VelocityReference,
  velocity_score,
)


def test_velocity_window_and_next_command(tmp_path):
  index = tmp_path / "reference.jsonl"
  index.write_text(json.dumps({"index": 1, "start": 0, "end": 2}) + "\n")
  motion = SimpleNamespace(
    motion_names=["left", "right"],
    motion_ends=torch.tensor([2, 4]),
    root_lin_vel_w=torch.tensor([[99.0, 0.0, 0.0]] * 2 + [[0.0, 2.0, 0.0]] * 2),
    root_ang_vel_w=torch.tensor([[0.0, 0.0, 99.0]] * 2 + [[0.0, 0.0, 0.5]] * 2),
    root_quat_w=torch.tensor([[0.70710678, 0.0, 0.0, 0.70710678]] * 4),
  )
  reference = VelocityReference(motion, str(index), "cpu")
  sources = torch.tensor([[REFERENCE, EXTERNAL]] * 2)
  windows = torch.zeros(2, dtype=torch.long)
  external = torch.tensor([[0.0, 0.0, 0.0, 0.3, -0.2, 0.1]] * 2)
  command, source = reference.at(
    sources, windows, external, torch.tensor([249, 250]), torch.tensor([3, 3])
  )
  torch.testing.assert_close(command, torch.tensor([[2.0, 0.0, 0.5], [0.3, -0.2, 0.1]]))
  assert source.tolist() == [REFERENCE, EXTERNAL]


def test_velocity_rewards_hold_still_and_mark_low_root():
  state = torch.zeros(2, 15)
  state[:, 2] = torch.tensor([0.8, 0.3])
  state[:, 3] = 1
  zero = torch.zeros(2, 1)

  def fk(pos, quat, joint, linear, angular, joint_vel):
    return pos[:, None], quat[:, None], linear[:, None], angular[:, None]

  reward, fall = velocity_score(
    state, zero, zero, torch.zeros(2, 3), torch.tensor([[-1.0, 1.0]]), fk, 0
  )
  torch.testing.assert_close(reward, torch.full((2,), 4.0))
  assert (fall > 0).tolist() == [False, True]


def test_ten_frame_turn_command_matches_distillation_window(tmp_path):
  index = tmp_path / "reference.jsonl"
  index.write_text('{"index": 0, "start": 0, "end": 2}\n')
  s = 2**-0.5
  motion = SimpleNamespace(
    motion_names=["turn", "other"],
    motion_ends=torch.tensor([2, 3]),
    root_quat_w=torch.tensor([[1., 0, 0, 0], [s, 0, 0, s], [1., 0, 0, 0]]),
    root_lin_vel_w=torch.tensor([[1., 0, 0], [0, 1., 0], [99., 0, 0]]),
    root_ang_vel_w=torch.zeros(3, 3),
  )
  ref = VelocityReference(motion, str(index), "cpu", per_frame_heading=True)
  frames = torch.arange(2)
  torch.testing.assert_close(ref.command(torch.zeros_like(frames), frames), reference_velocity(motion, frames))


def test_reference_clock_across_cut_clip_end_and_source_switch(tmp_path, monkeypatch):
  index = tmp_path / "refs.jsonl"
  names = ["walk@100-130", "walk@130-160", "walk@170-200", "turn@200-230"]
  motion = SimpleNamespace(
    motion_names=names, motion_ends=torch.arange(30, 121, 30),
    root_quat_w=torch.tensor([[1., 0., 0., 0.]]).repeat(120, 1),
    root_lin_vel_w=torch.arange(120.).view(-1, 1).expand(-1, 3),
    root_ang_vel_w=torch.zeros(120, 3),
  )
  index.write_text("".join(json.dumps(dict(index=i, start=0, end=30)) + "\n" for i in range(4)))
  ref = VelocityReference(motion, str(index), "cpu", per_frame_heading=True)
  assert ref.start_frames.tolist() == [0, 30, 60, 90]
  assert ref.windows.tolist() == [[0, 60], [0, 60], [60, 90], [90, 120]]

  cmd = object.__new__(VelocityMotionCommand)
  cmd._env = SimpleNamespace(episode_length_buf=torch.tensor([10, 250, 14, 0]), device="cpu")
  cmd.env_ids = torch.arange(4)
  cmd.velocity_row = torch.tensor([False, True, True, True])
  cmd.time_steps = torch.tensor([0, 29, 59, 60])
  cmd.windows = torch.tensor([0, 0, 1, 2])
  cmd.reference = ref
  monkeypatch.setattr(MotionCommand, "_update_command", lambda self, ids: None)
  monkeypatch.setattr(cmd, "set_time_steps", lambda ids, frames: cmd.time_steps.index_copy_(0, ids, frames))
  monkeypatch.setattr(torch, "randint", lambda high, shape, device: torch.full(shape, 3, device=device))
  cmd._update_command()
  assert cmd.time_steps.tolist() == [0, 30, 90, 60]
  assert cmd.windows.tolist() == [0, 0, 3, 2]

  # The imagined rows start from the same pre-step frames as the simulator.
  wm = object.__new__(VelocityWorldModelEnv)
  wm.age = torch.tensor([249, 13])
  wm.motion_times = torch.tensor([29, 59])
  wm.last_frame = ref.windows[torch.tensor([0, 1]), 1] - 1
  wm._update_goal = lambda: None
  wm._compute_commands()
  assert wm.motion_times.tolist() == [30, 59]
  assert wm.age.tolist() == [250, 14]
  goal, source = ref.at(
    torch.tensor([[EXTERNAL, REFERENCE], [REFERENCE, EXTERNAL]]),
    torch.tensor([0, 1]), torch.zeros(2, 6), wm.age, wm.motion_times,
  )
  assert source.tolist() == [REFERENCE, REFERENCE]
  torch.testing.assert_close(goal[0, 0], torch.tensor(30.))
  future = goal_window_indices(motion, wm.motion_times, wm.last_frame)
  assert future[0, 1] == 35 and (future[1] == 59).all()


def test_ten_frame_speed_reward_alignment_and_export():
  specs = [TaskSpec(name, 3, lambda *args: None) for name in ("motion", "velocity")]
  actor = MultiEncoderAE(
    6, 4, specs, {"motion": 0.5, "velocity": 0.5}, 4, (8,), 0.1, 10,
    velocity_history_encoder=True,
  )
  history = torch.randn(4, 10, 6, requires_grad=True)
  goal = torch.randn(4, 3)
  obs = TensorDict(
    {"history": history, "goal_motion": goal, "goal_velocity": goal,
     "align_reference": torch.tensor([False, False, True, False])}, [4],
  )
  actions = actor(obs)
  aux = actor.auxiliary_loss()
  assert (aux > 0).tolist() == [False, False, True, False]
  aux.sum().backward(retain_graph=True)
  assert history.grad is None
  assert all(p.grad is None for p in actor.decoder.parameters())
  assert all(p.grad is None for p in actor.encoders["motion"].parameters())
  assert any(p.grad.abs().sum() > 0 for p in actor.encoders["velocity"].parameters())
  actions[2:].sum().backward(retain_graph=True)
  assert history.grad[2:, :-1].abs().sum() > 0
  assert all(p.grad.count_nonzero() == 0 for p in actor.decoder.parameters())
  actions[:2].sum().backward()
  assert any(p.grad.count_nonzero() > 0 for p in actor.decoder.parameters())
  parts = [x.flatten(1) for x in history[2:].split([2, 4], dim=-1)]
  deployed = _SingleEncoderOnnx(actor, "velocity", [2, 4])
  torch.testing.assert_close(deployed(torch.cat([*parts, goal[2:]], dim=-1)), actions[2:])


def test_task_specific_starts_respect_slot_order():
  flags = ("terminated", "truncated")
  schema = {"row": FieldSpec(dtype=torch.long)}
  schema.update({name: FieldSpec(dtype=torch.bool) for name in flags})
  replay = ReplayBuffer(schema, 3, 4, "cpu")
  fields = {"row": torch.arange(4)}
  fields.update({name: torch.zeros(4, dtype=torch.bool) for name in flags})
  replay.insert(TensorDict(fields, batch_size=[4]))
  indices = torch.tensor([0, 1, 2, 3])
  sample = replay.sample(1, len(indices), env_indices=indices)
  torch.testing.assert_close(sample["row"][:, 0], indices)


def test_split_backward_uses_one_step_and_every_trajectory():
  learner = object.__new__(VelocityActorCritic)
  learner.max_rows_per_task_backward = 2
  learner.cfg = SimpleNamespace(grad_clip_value=0.1, horizon=1)
  learner.wm_env = SimpleNamespace(representation=SimpleNamespace(dt=0.02))
  learner.actor = torch.nn.Linear(1, 1, bias=False)
  learner.actor.auxiliary_stats = lambda: {}
  learner.actor_params = list(learner.actor.parameters())
  learner.actor.weight.detach().fill_(1)
  optimizer = torch.optim.SGD(learner.actor_params, lr=0.5)
  learner.actor_optimizers = [optimizer]
  calls = []
  optimizer.register_step_post_hook(lambda *args: calls.append(True))
  features = torch.arange(1, 11).float().unsqueeze(1) / 100
  coeff = torch.arange(1, 11).float().unsqueeze(1) / 10

  def rollout(part):
    assert len(part) <= 4
    assert torch.equal(part["is_velocity"], torch.arange(len(part)) >= len(part) // 2)
    losses = learner.actor(part["feature"]) * part["coefficient"]
    values = TensorDict({"critic": part["feature"]}, batch_size=part.batch_size)
    return -losses, losses.mean(), [values], values

  def fit(steps, final):
    torch.testing.assert_close(final.sort(dim=0).values, features)
    torch.testing.assert_close(steps["critic"][0].sort(dim=0).values, features)
    return {}

  learner._rollout_loss = rollout
  learner._fit_values = fit
  start = TensorDict(
    {"feature": features, "coefficient": coeff, "is_velocity": torch.arange(10) >= 5},
    batch_size=[10],
  )
  learner._update_batches(torch.stack([start]))
  assert len(calls) == 1
  expected = 1 - 0.5 * (features * coeff).mean()
  torch.testing.assert_close(learner.actor.weight.detach().squeeze(), expected)


def test_gait_penalty_uses_only_matching_reference_support_in_continuous_interior():
  from supermimic.tasks.gait_pose import GaitPoseReward

  gait = object.__new__(GaitPoseReward)
  gait.weight = 0.2
  gait.joints = list(range(4))
  gait.feet = [0, 1]
  gait.points = torch.zeros(2, 1, 3)
  gait.radii = torch.zeros(2, 1)
  gait.phase = torch.ones(200, dtype=torch.uint8)
  gait.physical_matches = torch.zeros((), dtype=torch.long)
  gait.reference = SimpleNamespace(
    motion=SimpleNamespace(joint_pos=torch.zeros(200, 4)),
    start_frames=torch.tensor([10]), windows=torch.tensor([[0, 180]]),
  )
  # Left stance, opposite stance, double support, no support, external command,
  # new excerpt, held final frame, new command period, excluded reference.
  frames = torch.tensor([50, 50, 50, 50, 50, 10, 179, 50, 70])
  gait.phase[70] = 0
  count = len(frames)
  pos = torch.zeros(count, 2, 3)
  pos[:, 1, 2] = 0.06
  pos[1, :, 2] = torch.tensor([0.06, 0.00])
  pos[2, :, 2] = 0
  pos[3, :, 2] = 0.06
  quat = torch.zeros(count, 2, 4)
  quat[..., 0] = 1
  age = torch.full_like(frames, 40)
  age[7] = 0
  ref = torch.ones_like(frames, dtype=torch.bool)
  ref[4] = False
  joint = torch.full((count, 4), 0.2, requires_grad=True)
  args = (joint, pos, quat, frames, torch.zeros_like(frames), age, ref)
  loss = gait.penalty(*args)
  assert 0 < loss[0] < gait.weight
  assert loss[1:].count_nonzero() == 0
  loss.sum().backward()
  assert joint.grad[0].min() > 0 and joint.grad[1:].count_nonzero() == 0
  assert gait.physical_matches.item() == 0
  gait.penalty(*args, record_physical=True)
  assert gait.physical_matches.item() == 1
