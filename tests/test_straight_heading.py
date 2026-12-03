import math

import torch

from supermimic.tasks.velocity import HEADING_WINDOW, straight_heading_step


def quat(angle):
  return torch.stack((torch.cos(angle / 2), angle*0, angle*0, torch.sin(angle / 2)), dim=-1)


def test_heading_window_tracks_net_change_and_resets_on_command_changes():
  yaw = torch.tensor([.022, -.022, 0., .022, .022, .022, .022], requires_grad=True)
  initial = torch.full_like(yaw, math.pi - .01)
  count = torch.zeros(len(yaw), dtype=torch.long)
  origin = torch.zeros(len(yaw), 2)
  external = torch.ones_like(count, dtype=torch.bool)
  for i in range(HEADING_WINDOW):
    cmd = torch.zeros(len(yaw), 3)
    cmd[:, 0] = 1
    if i == 10:
      cmd[3, 2], cmd[4, 0], cmd[5, 1] = .1, 0, .2
    external[6] = i != 10
    count, origin, cost, done = straight_heading_step(count, origin,
        quat(initial + yaw*i/HEADING_WINDOW), quat(initial + yaw*(i+1)/HEADING_WINDOW), cmd, external)
    if i < HEADING_WINDOW-1:
      assert not done.any() and not cost.any()
  assert done.tolist() == [True,True,True,False,False,False,False]
  assert count.tolist() == [0,0,0,14,14,14,14]
  torch.testing.assert_close(cost[0],cost[1])
  assert cost[0] > 0 and cost[2:].abs().max() < 1e-8
  cost.sum().backward()
  assert yaw.grad[0] > 0 and yaw.grad[1] < 0 and torch.isfinite(yaw.grad).all()
