"""同一组外部指令用于走跑对照，两种训练共享采集与模型展开的速度曲线。"""

import torch

COMMAND_STEPS = 250


def speed_envelope(age):
  """每个 250 步外部周期包含静止、加速、保持、制动和停稳。"""
  return torch.minimum((age - 15) / 65, (230 - age) / 70).clamp(0, 1)


class NavigationCommands:
  def __init__(self, num_envs, steps, period, seed, device, *, mixed=False):
    self.period = period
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
      self.family[order[round(0.5 * num_envs) : round(0.8 * num_envs)]] = 1
      self.family[order[round(0.8 * num_envs) :]] = 2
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
      gears = x.new_tensor([0.30, 0.75, 1.25, 2.0])
      cruise = (gears[(mode * 4).long()] + (x - 0.5) * 0.10).clamp(max=2.0)
      self.targets[:, straight] = 0
      self.targets[:, straight, 0] = cruise[:, straight]
      long_periods = torch.randint(500, 1001, (num_envs,), device=device, generator=rng)
      self.period = torch.where(straight, long_periods, period)
      self.offsets = (
        torch.rand(num_envs, device=device, generator=rng) * self.period
      ).long()
      self.external_steps = torch.zeros(3, dtype=torch.long, device=device)

  def at(self, step):
    tick = self.offsets + step
    period = torch.div(tick, self.period, rounding_mode="floor")
    pair = torch.stack((period, period + 1), dim=1)
    return (
      tick % self.period,
      self.sources[pair, self.ids[:, None]],
      self.targets[pair, self.ids[:, None]],
    )
