"""同一组外部指令用于走跑对照，两种训练共享采集与模型展开的速度曲线。"""

import torch

from supermimic.tasks.palm_walk import STAND_ROUTE, SLOWDOWN_ROUTE

COMMAND_STEPS = 250
TRANSITION_PERIOD = 480
TRANSITION_UP, TRANSITION_HIGH, TRANSITION_DOWN, TRANSITION_LOW = 30, 210, 250, 430
PARK_PERIOD, PARK_BRAKE, PARK_HOLD = 470, 220, 320


def transition_period(phase):
  return TRANSITION_LOW + (phase or {}).get("transition_low_hold_steps", TRANSITION_PERIOD - TRANSITION_LOW)


def transition_speed(age, high, period=TRANSITION_PERIOD):
  age = age % period
  up = ((age - TRANSITION_UP) / (TRANSITION_HIGH - TRANSITION_UP)).clamp(0, 1)
  down = ((age - TRANSITION_DOWN) / (TRANSITION_LOW - TRANSITION_DOWN)).clamp(0, 1)
  return 0.10 + (high - 0.10) * (up - down)


def park_speed(age, high):
  age = age % PARK_PERIOD
  start = ((age - 50) / 100).clamp(0, 1)
  brake = ((PARK_HOLD - age) / (PARK_HOLD - PARK_BRAKE)).clamp(0, 1)
  return high * start * brake


def speed_envelope(age):
  """每个 250 步外部周期包含静止、加速、保持、制动和停稳。"""
  return torch.minimum((age - 15) / 65, (230 - age) / 70).clamp(0, 1)


class NavigationCommands:
  def __init__(
    self,
    num_envs,
    steps,
    period,
    seed,
    device,
    *,
    mixed=False,
    phase=None,
    low_speed=0.0,
    palm_routes=False,
  ):
    self.period = period
    self.palm_routes = palm_routes
    rng = torch.Generator(device=device).manual_seed(seed)
    self.ids = torch.arange(num_envs, device=device)
    self.offsets = torch.randint(period, (num_envs,), generator=rng, device=device)
    size = (steps // period + 4, num_envs)
    self.sources = torch.randint(1, 3, size, device=device, generator=rng)
    draws = torch.rand((*size, 4), device=device, generator=rng)
    mode, x, y, yaw = draws.unbind(-1)
    # 50% straight forward, 10% reverse, 15% curved forward, 10% side,
    # 5% turn in place and 10% stand. Components share the same time envelope.
    forward = torch.where(mode < 0.5, 2 * x, torch.where(mode < 0.6, -1.5 * x, 0.0))
    forward = torch.where((mode >= 0.6) & (mode < 0.75), 2 * x, forward)
    lateral = torch.where((mode >= 0.75) & (mode < 0.85), 1.32 * (2 * y - 1), 0.0)
    turn = torch.where((mode >= 0.6) & (mode < 0.75), (2 * yaw - 1) * 1.4, 0.0)
    turn = torch.where((mode >= 0.85) & (mode < 0.9), (2 * yaw - 1) * 3.35, turn)
    self.targets = torch.stack((forward, lateral, turn), dim=-1)
    if mixed:
      # Equal numbers of physical steps per environment keep duration from
      # oversampling the long segments. Source selection stays independent.
      order = torch.randperm(num_envs, generator=rng, device=device)
      self.family = torch.zeros(num_envs, dtype=torch.long, device=device)
      families = (
        phase["external_families"] if phase else {"walk_stop": 0.5, "combined": 0.3}
      )
      first = round(families["walk_stop"] * num_envs)
      second = round((families["walk_stop"] + families["combined"]) * num_envs)
      self.family[order[first:second]] = 1
      self.family[order[second:]] = 2
      combined = self.family == 1
      straight = self.family == 2
      vx = 3.5 * x - 1.5
      vy = 1.32 * (2 * y - 1)
      wz = 3.35 * (2 * yaw - 1)
      # Equal shares of fore/aft + turn, side + turn, fore/aft + side.
      compound = torch.stack(
        (
          vx.masked_fill((mode >= 1 / 3) & (mode < 2 / 3), 0),
          vy.masked_fill(mode < 1 / 3, 0),
          wz.masked_fill(mode >= 2 / 3, 0),
        ),
        dim=-1,
      )
      self.targets[:, combined] = compound[:, combined]
      if phase and phase.get("small_correction_commands"):
        correction = order[first:first + (second - first) // 2]
        forward = 0.10 + 0.40 * x[:, correction]
        side = (2 * y[:, correction] - 1) * (0.40 * forward).clamp(max=0.08)
        yaw_rate = 0.20 * (2 * yaw[:, correction] - 1)
        self.targets[:, correction] = torch.stack((forward, side, yaw_rate), dim=-1)
      gears = x.new_tensor([0.30, 0.75, 1.25, 2.0])
      cruise = (gears[(mode * 4).long()] + (x - 0.5) * 0.10).clamp(max=2.0)
      self.targets[:, straight] = 0
      self.targets[:, straight, 0] = cruise[:, straight]
      if phase:
        self.targets[:, straight] = self.long_targets(
          phase, low_speed, draws[:, straight]
        )
      limits = phase["long_period_steps"] if phase else (500, 1000)
      transition_steps = transition_period(phase)
      reserve_transition = bool(
        phase and phase.get("transition_fraction", 0) and not palm_routes
        and limits[0] <= transition_steps <= limits[1]
      )
      long_periods = torch.randint(
        limits[0], limits[1] + 1 - reserve_transition, (num_envs,), device=device, generator=rng
      )
      if reserve_transition:
        long_periods += long_periods >= transition_steps
      self.period = torch.where(straight, long_periods, period)
      if phase and not palm_routes and phase.get("parking_fraction", 0):
        selected = order[:round(phase["parking_fraction"] * first)]
        self.period[selected] = PARK_PERIOD
        self.sources[:, selected] = 2
        self.targets[:, selected] = 0
        park_gears = x.new_tensor(phase.get("parking_gears", [0.50]))
        self.targets[:, selected, 0] = park_gears[(x[:, selected] * len(park_gears)).long()]
      if palm_routes:
        # 各来路使用独立环境，配以等量的参考环境，使速度任务两种来源各占一半。
        long_ids = order[second:]
        n = round(len(long_ids) * 0.5 * 0.75 * 0.5)
        focus_ids = long_ids[:n]
        self.sources[:, focus_ids] = 2
        self.sources[:, long_ids[n:2*n]] = 1
        self.period[focus_ids[:n//2]] = STAND_ROUTE
        self.period[focus_ids[n//2:]] = SLOWDOWN_ROUTE
        self.targets[:, focus_ids] = 0
        self.targets[:, focus_ids, 0] = torch.where(
          mode[:, focus_ids] < 0.75, 0.15, 0.15 + 0.05 * x[:, focus_ids])
      if phase and not palm_routes and phase.get("transition_fraction", 0):
        long_ids = order[second:]
        count = round(phase["transition_fraction"] * len(long_ids))
        selected = long_ids[:count]
        self.period[selected] = transition_steps
        self.targets[:, selected] = 0
        high = x.new_tensor([0.35, 0.45, 0.50])
        self.targets[:, selected, 0] = high[(x[:, selected] * len(high)).long()]
      self.offsets = (
        torch.rand(num_envs, device=device, generator=rng) * self.period
      ).long()
      if palm_routes:
        self.offsets[focus_ids] = 0
      self.external_steps = torch.zeros(3, dtype=torch.long, device=device)

  @staticmethod
  def long_targets(phase, low_speed, draws):
    direction, gear, jitter, focus = draws.unbind(-1)
    speeds = gear.new_tensor(phase["long_forward_gears"])
    probabilities = phase["long_forward_probabilities"]
    if isinstance(probabilities, list):
      index = torch.bucketize(
        gear.contiguous(), gear.new_tensor(probabilities).cumsum(0)[:-1]
      )
    else:
      index = (gear * len(speeds)).long()
    vx = speeds[index]
    if low_speed:
      vx = torch.where(focus < 0.5, low_speed, vx)
    lo, hi = phase.get("gear_jitter_m_s", phase.get("forward_jitter_m_s"))
    vx = (vx + lo + jitter * (hi - lo)).clamp(max=phase["max_forward_m_s"])
    xy = torch.stack((vx, torch.zeros_like(vx)), dim=-1)
    if "long_direction_fraction" in phase:
      shares = phase["long_direction_fraction"]
      start = shares["forward"]
      for key, field in (
        ("reverse", "reverse_vx"),
        ("side", "side_vy"),
        ("diagonal", "diagonal_vxy"),
      ):
        choices = gear.new_tensor(phase[field])
        values = choices[(gear * len(choices)).long()]
        if key != "diagonal":
          zero = torch.zeros_like(values)
          values = torch.stack(
            (values, zero) if key == "reverse" else (zero, values), dim=-1
          )
        xy = torch.where(
          ((direction >= start) & (direction < start + shares[key]))[..., None],
          values,
          xy,
        )
        start += shares[key]
    return torch.cat((xy, torch.zeros_like(vx[..., None])), dim=-1)

  def enable_stance(
    self,
    gears,
    *,
    side_vy=(),
    reverse_vx=(),
    side_prob: float = 0.0,
    reverse_prob: float = 0.0,
  ):
    self.regular_offsets = self.offsets.clone()
    self.stance_tick = torch.full_like(self.ids, -1)
    self.stance_gears = self.targets.new_tensor(gears)
    self.stance_side_gears = self.targets.new_tensor(side_vy) if len(side_vy) else None
    self.stance_rev_gears = self.targets.new_tensor(reverse_vx) if len(reverse_vx) else None
    self.stance_side_prob = float(side_prob) if self.stance_side_gears is not None else 0.0
    self.stance_rev_prob = float(reverse_prob) if self.stance_rev_gears is not None else 0.0
    self.stance_target = torch.zeros_like(self.targets[0])

  def clear_stance(self, ids):
    self.offsets[ids] = self.regular_offsets[ids]
    self.stance_tick[ids] = -1

  def start_from_stance(self, ids, step):
    # 将选中环境的当前外部周期对齐重置时刻，原指令表供以后的重置复用。
    self.offsets[ids] -= (self.offsets[ids] + step) % self.period[ids]
    self.stance_tick[ids] = step
    n = len(ids)
    if n == 0:
      return
    self.stance_target[ids] = 0.0
    gear = torch.randint(len(self.stance_gears), (n,), device=ids.device)
    self.stance_target[ids, 0] = self.stance_gears[gear]
    if self.stance_side_prob > 0.0 or self.stance_rev_prob > 0.0:
      u = torch.rand(n, device=ids.device)
      if self.stance_side_prob > 0.0:
        m_side = u < self.stance_side_prob
        if m_side.any():
          s_idx = torch.randint(len(self.stance_side_gears), (int(m_side.sum()),), device=ids.device)
          s_ids = ids[m_side]
          self.stance_target[s_ids, 0] = 0.0
          self.stance_target[s_ids, 1] = self.stance_side_gears[s_idx]
      if self.stance_rev_prob > 0.0:
        m_rev = (u >= self.stance_side_prob) & (u < self.stance_side_prob + self.stance_rev_prob)
        if m_rev.any():
          r_idx = torch.randint(len(self.stance_rev_gears), (int(m_rev.sum()),), device=ids.device)
          r_ids = ids[m_rev]
          self.stance_target[r_ids, 0] = self.stance_rev_gears[r_idx]
          self.stance_target[r_ids, 1] = 0.0

  def stance_cycle(self, step):
    return (self.stance_tick >= 0) & (step - self.stance_tick < self.period)

  def at(self, step):
    tick = self.offsets + step
    period = torch.div(tick.clamp_min(0), self.period, rounding_mode="floor")
    pair = torch.stack((period, period + 1), dim=1)
    sources = self.sources[pair, self.ids[:, None]]
    targets = self.targets[pair, self.ids[:, None]]
    if hasattr(self, "stance_tick") and not self.palm_routes:
      active = self.stance_cycle(step)
      targets[:, 0] = torch.where(active[:, None], self.stance_target, targets[:, 0])
      sources[:, 0] = torch.where(active, 2, sources[:, 0])
    return tick % self.period, sources, targets
