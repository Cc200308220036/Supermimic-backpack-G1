import torch

from supermimic.tasks.hand_clearance import HandClearance


def test_clearance_penalty_actively_separates_either_hand_and_has_finite_gradient():
  cost = object.__new__(HandClearance)
  cost.margin, cost.weight = 0.01, 0.1
  cost.hands, cost.hips = [0, 1], [2]
  cost.hip_centers = torch.zeros(1, 3)
  cost.hip_rotations = torch.eye(3)[None]
  cost.hand_points = torch.zeros(2, 1, 3)
  cost.half_box = torch.full((1, 3), 0.025)
  cost.radius = torch.tensor([0.005])
  cost.physical_samples = torch.zeros((), dtype=torch.long)
  cost.physical_under_margin = torch.zeros(2, dtype=torch.long)
  positions = torch.tensor(
    [
      [[0.035, 0, 0], [-0.06, 0, 0], [0, 0, 0]],
      [[0.06, 0, 0], [-0.035, 0, 0], [0, 0, 0]],
      [[0.06, 0, 0], [-0.06, 0, 0], [0, 0, 0]],
    ],
    requires_grad=True,
  )
  orientation = torch.tensor([1.0, 0, 0, 0]).expand(3, 3, 4).clone().requires_grad_()
  expected = torch.tensor([[0.005, 0.03], [0.03, 0.005], [0.03, 0.03]])
  torch.testing.assert_close(cost.distances(positions, orientation), expected)
  torch.testing.assert_close(cost.distances(positions + 5, orientation), expected)
  loss = cost.penalty(positions, orientation, record_physical=True)
  torch.testing.assert_close(loss, torch.tensor([0.00625, 0.00625, 0]))
  loss.sum().backward()
  assert torch.isfinite(positions.grad).all() and torch.isfinite(orientation.grad).all()
  assert positions.grad[0, 0, 0] < 0 and positions.grad[1, 1, 0] > 0
  assert cost.report()["under_margin_left_right"] == [1, 1]
