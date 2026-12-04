from types import SimpleNamespace

import torch
from tensordict import TensorDict

from supermimic.envs.velocity_world_model_env import VelocityWorldModelEnv
from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.tasks.external_motion import ExternalMotionMatcher
from supermimic.tasks.navigation_commands import NavigationCommands, speed_envelope
from supermimic.tasks.velocity import VelocityReference, _navigation_time_out


def test_slow_steady_selection_preserves_fallbacks_and_balances_joint_matches():
  matcher = object.__new__(ExternalMotionMatcher)
  matcher.steady_bones = torch.tensor([True, False, True])
  matcher.steady_generator = torch.Generator().manual_seed(43)
  matcher.steady_counts = torch.zeros(5, dtype=torch.long)
  cases = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]], dtype=torch.bool)
  ok = torch.cat((cases, cases[-1:].repeat(6000, 1)))
  active = torch.ones(len(ok), dtype=torch.bool)
  active[3] = False
  matcher.select_steady_source(ok, active)
  assert torch.equal(ok[:4], cases)
  assert torch.equal(ok[4:, 0], ok[4:, 2])
  assert (ok[4:, 0] ^ ok[4:, 1]).all()
  bones = int(ok[4:, 0].sum())
  assert 3850 <= bones <= 4150
  assert matcher.steady_counts.tolist() == [1, 1, 1, bones, 6000 - bones]


def test_collection_and_imagination_share_external_command_through_switch():
  first = NavigationCommands(64, 10000, 250, 42, "cpu")
  second = NavigationCommands(64, 10000, 250, 42, "cpu")
  ref = object.__new__(VelocityReference)
  ref.navigation = True
  ref.command = lambda windows, frames: torch.zeros(len(frames), 3)
  frames = torch.zeros(64, dtype=torch.long)
  age, source, targets = first.at(224)
  for delta in (0, 1, 16, 32):
    live_age, live_source, live_targets = second.at(224 + delta)
    live = ref.at(live_source, frames, live_targets, live_age, frames)
    imagined = ref.at(source, frames, targets, age + delta, frames)
    for a, b in zip(live, imagined, strict=True):
      torch.testing.assert_close(a, b)
  torch.testing.assert_close(
    speed_envelope(torch.tensor([0, 15, 80, 160, 230, 249])),
    torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
  )


def test_matched_teacher_advances_and_expires_without_changing_commands(monkeypatch):
  wm = object.__new__(VelocityWorldModelEnv)
  wm.start_arms = None
  wm.teacher_frame = torch.tensor([100, 200, 300, 400])
  wm.teacher_age = torch.tensor([10, 40, 235, 4])
  wm.age = wm.teacher_age + 16
  wm.teacher_valid = torch.tensor([False, True, True, False])
  wm.velocity_row = torch.tensor([False, True, True, True])
  wm.align_reference = torch.tensor([False, False, False, True])
  wm.teacher_yaw = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(4, 1)
  wm.aux_state = torch.cat((torch.zeros(4, 3), wm.teacher_yaw), dim=1)
  wm.motion = None
  wm.representation = SimpleNamespace(
    compute_wm_goal=lambda motion, f, aux: (None, f[:, None].float())
  )
  wm.command = torch.randn(4, 3)
  monkeypatch.setattr(
    WorldModelEnv,
    "get_observations",
    lambda self: TensorDict(
      {
        "goal_motion": torch.zeros(4, 1),
        "goal_velocity": self.command,
        "critic": torch.zeros(4, 1),
      },
      [4],
    ),
  )
  obs = wm.get_observations()
  assert obs["align_reference"].tolist() == [False, True, False, True]
  assert obs["goal_motion"].flatten().tolist() == [0.0, 216.0, 0.0, 0.0]
  torch.testing.assert_close(obs["goal_velocity"], wm.command)


def test_match_requires_external_command_compatible_with_demo_and_support():
  matcher = object.__new__(ExternalMotionMatcher)
  matcher.device = torch.device("cpu")
  matcher.generator = torch.Generator().manual_seed(42)
  matcher.counts = torch.tensor([1])
  matcher.starts = torch.tensor([0])
  matcher.frames = torch.tensor([2])
  matcher.features = torch.zeros(1, 22)
  matcher.features[:, -1] = 1  # 示范为左脚支撑。
  matcher.seen = torch.zeros(4, 4, 4, 1, dtype=torch.long)
  matcher.offered = torch.zeros(4, 4, dtype=torch.long)
  matcher.motion = SimpleNamespace(
    fk=lambda *args: (None, None, None, None),
    root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(3, 1),
  )
  support = torch.tensor([1, 2, 1, 1, 1])
  matcher.foot_features = lambda *args: (torch.zeros(5, 12), support)
  state = torch.zeros(5, 71)
  state[:, 3] = 1
  targets = torch.zeros(5, 6)
  targets[2, 0] = 1.5
  batch = TensorDict(
    {
      "state": state,
      "velocity_age": torch.full((5,), 100),
      "velocity_external": targets,
      "velocity_goal": targets[:, :3],
      "velocity_row": torch.tensor([True, True, True, True, False]),
      "velocity_source": torch.tensor([[2, 2], [2, 2], [2, 2], [1, 1], [2, 2]]),
    },
    [5],
  )
  matcher.attach(batch)
  assert batch["teacher_valid"].tolist() == [True, False, False, False, False]
  assert batch["teacher_frame"][0].item() == 2
  assert matcher.offered.sum().item() == 3
  assert matcher.seen[:, :, 1].sum().item() == 1


def test_mixed_navigation_physical_time_and_replay_across_different_periods():
  steps = 50_000
  nav = NavigationCommands(2048, steps, 250, 42, "cpu", mixed=True)
  ref = object.__new__(VelocityReference)
  ref.navigation = True
  ref.command = lambda windows, frames: torch.zeros(len(frames), 3)
  frames = torch.zeros_like(nav.ids)
  long = nav.family == 2
  assert nav.period[long].min() >= 500 and nav.period[long].max() <= 1000
  assert (nav.targets[:, long, 0] > 0).all() and (nav.targets[:, long, 1:] == 0).all()
  compound = nav.targets[:, nav.family == 1]
  assert (compound.ne(0).sum(-1) == 2).float().mean() > 0.999
  left = torch.arange(len(nav.sources))[:, None] * nav.period - nav.offsets
  span = (left + nav.period).clamp(0, steps) - left.clamp(0, steps)
  offered = ((nav.sources == 2) * span).sum(0)
  fractions = (
    torch.stack([offered[nav.family == i].sum() for i in range(3)]) / offered.sum()
  )
  torch.testing.assert_close(
    fractions, torch.tensor([0.5, 0.3, 0.2]), rtol=0, atol=0.01
  )
  assert 0.49 < offered.sum() / (len(nav.ids) * steps) < 0.51
  for t in (0, 247, 750, steps - 33):
    age, src, peak = nav.at(t)
    for dt in (0, 15, 30, 32):
      live_age, live_src, live_peak = nav.at(t + dt)
      expected = ref.at(live_src, frames, live_peak, live_age, frames, nav.period)
      replay = ref.at(src, frames, peak, age + dt, frames, nav.period)
      for a, b in zip(replay, expected, strict=True):
        torch.testing.assert_close(a, b)
      cruise = long & (live_src[:, 0] == 2)
      torch.testing.assert_close(expected[0][cruise], live_peak[cruise, 0])


def test_time_limit_allows_cruise_to_finish():
  cmd = SimpleNamespace(
    period=torch.tensor([250, 750, 750, 750]),
    age=torch.tensor([100, 500, 749, 501]),
    sources=torch.tensor([[2, 2], [2, 1], [2, 1], [1, 2]]),
  )
  env = SimpleNamespace(
    command_manager=SimpleNamespace(get_term=lambda _: cmd),
    max_episode_length=500,
    episode_length_buf=torch.full((4,), 501),
  )
  assert _navigation_time_out(env).tolist() == [True, False, True, True]
