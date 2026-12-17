import math
import json
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from supermimic.models import MultiEncoderAE
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.tasks.external_motion import ExternalMotionMatcher
from supermimic.tasks.natural_walk import NaturalWalk
from supermimic.tasks.navigation_commands import (
  PARK_BRAKE, PARK_HOLD, PARK_PERIOD, TRANSITION_LOW, TRANSITION_PERIOD,
  NavigationCommands, transition_period, transition_speed,
)
from supermimic.tasks.velocity import EXTERNAL, VelocityReference, direction_cost, segment_origin
from tests.conftest import make_actor_obs, make_actor_specs


def rotation(yaw):
  half = yaw / 2
  return torch.stack((half.cos(), half * 0, half * 0, half.sin()), dim=-1)


def test_parking_reference_keeps_zero_command_until_the_next_period():
  reference = VelocityReference.__new__(VelocityReference)
  reference.navigation = True
  reference.park_routes = True
  ages = torch.tensor([PARK_BRAKE, PARK_BRAKE + 50, PARK_HOLD, PARK_PERIOD - 1])
  empty = torch.zeros_like(ages)
  reference.command = lambda window, frame: torch.zeros(len(frame), 3)
  source = torch.full((len(ages), 2), EXTERNAL)
  targets = torch.tensor([[0.50, 0, 0, 0.50, 0, 0]]).expand(len(ages), -1)
  period = torch.full_like(ages, PARK_PERIOD)
  result, _ = reference.at(source, empty, targets, ages, empty, period)
  torch.testing.assert_close(result[:, 0], torch.tensor([0.50, 0.25, 0.0, 0.0]))
  assert not result[:, 1:].any()


def test_extended_transition_preserves_low_speed_until_restart():
  period = transition_period({"transition_low_hold_steps": 250})
  reference = VelocityReference.__new__(VelocityReference)
  reference.navigation = True
  reference.transition_routes = True
  reference.transition_period = period
  ages = torch.tensor([TRANSITION_LOW, TRANSITION_PERIOD + 10, period - 1, period + 210])
  empty = torch.zeros_like(ages)
  reference.command = lambda window, frame: torch.zeros(len(frame), 3)
  source = torch.full((len(ages), 2), EXTERNAL)
  targets = torch.tensor([[.50, 0, 0, .35, 0, 0]]).expand(len(ages), -1)
  result, _ = reference.at(source, empty, targets, ages, empty, torch.full_like(ages, period))
  torch.testing.assert_close(result[:, 0], torch.tensor([.10, .10, .10, .35]))


def test_direction_replay_keeps_first_angle_and_sidewalk_frame():
  heading = torch.tensor([math.pi - 0.01, math.pi / 2])
  before = rotation(heading)
  cmd = torch.tensor([[1.0, 0, 0], [0.0, 1.0, 0]])
  external = torch.ones(2, dtype=torch.bool)
  origin = segment_origin(torch.zeros(2, 2), before, cmd, external)
  for i in range(1, 76):
    origin = segment_origin(origin, rotation(heading + 0.001 * i), cmd, external)
  target = dict(
    heading_weight=0.25,
    heading_scale_rad=0.1,
    perpendicular_velocity_weight=0.1,
    perpendicular_velocity_scale_m_s=0.03,
  )
  cost = direction_cost(
    origin, rotation(heading + 0.075), torch.zeros(2, 3), cmd, target
  )
  torch.testing.assert_close(cost, torch.full_like(cost, 0.25 * 0.5 * 0.75**2))
  # 第二个环境航向90度，向左侧行走对应世界负X；正Y速度产生横移。
  v = torch.tensor([[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
  assert direction_cost(origin, before, v, cmd, target).abs().max() < 1e-6
  v[1, 1] = 0.03
  torch.testing.assert_close(
    direction_cost(origin, before, v, cmd, target)[1], torch.tensor(0.05)
  )
  torch.testing.assert_close(segment_origin(origin, before, cmd * 0, external), origin)
  cmd[:, 2] = 0.1
  assert not segment_origin(origin, before, cmd, external).any()


def test_straight_line_cost_measures_sideways_speed_against_start_heading():
  yaw = torch.tensor([math.pi / 2, math.pi / 2])
  start = rotation(yaw)
  commands = torch.tensor([[0.3, 0, 0], [0, 0.3, 0]])
  origin = segment_origin(
    torch.zeros(2, 2), start, commands, torch.ones(2, dtype=torch.bool)
  )
  heading = yaw + math.pi / 6
  current = rotation(heading)
  forward = torch.stack((heading.cos(), heading.sin(), torch.zeros_like(yaw)), dim=1)
  sideways = torch.stack((-heading.sin(), heading.cos(), torch.zeros_like(yaw)), dim=1)
  velocity = 0.3 * torch.stack((forward[0], sideways[1]))
  settings = dict(
    heading_weight=0.0,
    heading_scale_rad=0.06,
    perpendicular_velocity_weight=0.15,
    perpendicular_velocity_scale_m_s=0.025,
  )
  torch.testing.assert_close(
    direction_cost(origin, current, velocity, commands, settings), torch.zeros(2)
  )
  settings["forward_in_start_frame"] = True
  torch.testing.assert_close(
    direction_cost(origin, current, velocity, commands, settings), torch.tensor([0.825, 0.0])
  )


def test_arm_loss_only_updates_velocity_encoder_and_uses_valid_rows():
  actor = MultiEncoderAE(
    68,
    29,
    make_actor_specs(),
    {"motion": 0.5, "velocity": 0.5},
    32,
    (32,),
    0.0,
    1,
    velocity_history_encoder=True,
  )
  actor.arm_ids = torch.arange(15, 29)
  actor.arm_scale = torch.linspace(0.07, 0.44, 14)
  actor.arm_angle = 0.35
  actor.arm_weight = 0.005
  obs = make_actor_obs(8)
  obs["history"].requires_grad_()
  obs["arm_valid"] = torch.tensor([False] * 4 + [True, False, False, False])
  obs["align_reference"] = torch.ones(8, dtype=torch.bool)
  actor(obs)
  loss = actor.auxiliary_loss()
  assert loss.nonzero().flatten().tolist() == [4]
  loss.sum().backward()
  assert any(
    p.grad is not None and p.grad.norm() > 0
    for p in actor.encoders["velocity"].parameters()
  )
  assert all(
    p.grad is None
    for p in (*actor.decoder.parameters(), *actor.encoders["motion"].parameters())
  )
  assert obs["history"].grad is None


def test_slow_matching_separates_steady_acceleration_and_missing_brake():
  matcher = object.__new__(ExternalMotionMatcher)
  matcher.reviewed = torch.tensor([1, 3, 5])
  matcher.review_phase = torch.tensor([1, 2, 2])
  matcher.halves = torch.tensor(
    [
      [[0.15, 0, 0], [0.2, 0, 0]],
      [[0.29, 0, 0], [0.31, 0, 0]],
      [[0.12, 0, 0], [0.48, 0, 0]],
    ]
  )
  ok = torch.ones(5, 4, dtype=torch.bool)
  matcher.natural_filter(
    ok,
    torch.tensor([1, 1, 1, 1, 0], dtype=torch.bool),
    torch.tensor([1, 2, 2, 3, 2]),
    torch.tensor([0.15, 0.30, 0.15, 0.20, 0.75]),
  )
  assert ok.tolist() == [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [1, 1, 1, 1],
  ]


def test_transition_teacher_looks_ahead_within_the_same_clip(tmp_path):
  exclusions = tmp_path / "exclusions.json"
  exclusions.write_text(json.dumps({"excluded_sources": []}))
  selection = tmp_path / "selection.json"
  selection.write_text(json.dumps({"clips": [
    dict(data_source="G1-sim", source_id="sample", phase=phase,
         source_time_s=[lo / 50, hi / 50], forward_m_s=.3,
         teacher_lookahead_in_clip=phase != "持续前行")
    for phase, lo, hi in (("起步加速", 50, 95), ("升速", 95, 137),
                         ("持续前行", 140, 245), ("减速", 300, 430))
  ]}))
  motion = SimpleNamespace(motion_ends=torch.tensor([430]), motion_names=["sample@0-430"])
  ref = SimpleNamespace(windows=torch.tensor([[0, 430]]), start_frames=torch.zeros(1, dtype=torch.long),
                        command=lambda ix, starts: torch.zeros(len(ix), 3))
  design = dict(inputs=dict(existing_exclusions=str(exclusions), added_excluded_sources=[],
                            natural_selection=str(selection), natural_speed_bin_edges_m_s=[],
                            natural_speed_bin_sampling_probability=[1.0], transition_matching=True),
                shared=dict(arm_aux=dict(angle_scale_rad=.35), motion_sampling=dict(natural=.2),
                            velocity_reference_sampling=dict(natural=.5)))
  data = NaturalWalk(motion, ref, design, 32, 1)
  assert set(data.phase_at_start.values()) == {1, 2, 3, 4}
  assert data.phase_at_start[79] == 1 and data.phase_at_start[119] == 4
  assert data.phase_at_start[329] == 3 and 354 not in data.phase_at_start
  assert data.acceleration_ranges == [(50, 95, 0)]
  assert all(data.phase_at_start[frame] == 2 for frame in data.frames.tolist())


def test_continuous_speed_commands_use_the_same_clock_in_rollout():
  ref = object.__new__(VelocityReference)
  ref.navigation = ref.transition_routes = True
  ref.command = lambda windows, frames: torch.zeros(len(frames), 3)
  ages = torch.tensor([30, 120, 210, 250, 340, 430, TRANSITION_PERIOD, TRANSITION_PERIOD + 120])
  target = torch.tensor([[.50, 0, 0, .35, 0, 0]]).expand(len(ages), -1)
  sources = torch.full((len(ages), 2), 2)
  index = torch.zeros(len(ages), dtype=torch.long)
  command = ref.at(sources, index, target, ages, index, torch.full_like(ages, TRANSITION_PERIOD))[0]
  expected = torch.tensor([.10, .30, .50, .50, .30, .10, .10, .225])
  torch.testing.assert_close(command[:, 0], expected)
  torch.testing.assert_close(transition_speed(ages[:6], .50), expected[:6])


def test_stance_command_rebuilds_same_curve_in_imagination():
  nav = NavigationCommands(64, 2000, 250, 42, "cpu", mixed=True)
  nav.enable_stance([0.3, 0.5, 0.75])
  nav.start_from_stance(nav.ids, 70)
  ref = object.__new__(VelocityReference)
  ref.navigation = True
  ref.standing_schedule = {"hold_steps": 50, "ramp_steps": 50}
  ref.command = lambda windows, frames: torch.zeros(len(frames), 3)
  for start in [70, 110, 125, 170, 355]:
    age, source, peaks = nav.at(start)
    for dt in (0, 15, 32):
      live_age, live_src, live_peaks = nav.at(start + dt)
      live = ref.at(live_src, nav.ids, live_peaks, live_age, nav.ids, nav.period, nav.stance_cycle(start + dt))[0]
      replay = ref.at(source, nav.ids, peaks, age + dt, nav.ids, nav.period, nav.stance_cycle(start))[0]
      torch.testing.assert_close(live, replay)
      if start + dt < 120:
        assert live.abs().max() == 0
      if start + dt == 125:
        assert (live[:, 0] > 0).all()


def test_real_replay_balances_sources_and_keeps_causal_history_after_wrap():
  schema = {
    k: FieldSpec(dtype=torch.bool) for k in ("terminated", "truncated", "natural_start")
  }
  schema.update(velocity_source=FieldSpec(2, dtype=torch.long), actor_obs=FieldSpec(1))
  buffer = ReplayBuffer(schema, 12, 8)
  envs = torch.arange(8)
  for t in range(20):
    source = (envs >= 6).long() + 1
    buffer.insert(
      TensorDict(
        dict(
          terminated=envs == -1,
          truncated=envs == -1,
          natural_start=(envs == 0) | (envs == 4),
          velocity_source=source[:, None].expand(-1, 2),
          actor_obs=(100 * envs[:, None] + t).float(),
        ),
        [8],
      )
    )
  batch = buffer.natural_velocity_starts(10, 40, 0.2, 0.5)
  assert batch["natural_start"][:20].sum() == 4
  assert batch["natural_start"][20:30].sum() == 5
  assert (batch["velocity_source"][20:30, 0] == 1).all()
  assert (batch["velocity_source"][30:, 0] == 2).all()
  diff = batch["sensor_window"].diff(dim=1)
  assert ((diff == 1) | (diff == 0)).all()
  torch.testing.assert_close(batch["actor_obs"], batch["sensor_window"][:, -1])
