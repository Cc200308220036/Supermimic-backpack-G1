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


def test_soft_contact_penalizes_penetration_and_inward_impact_only():
  cost = object.__new__(HandClearance)
  cost.margin, cost.weight, cost.scale_m = 0.002, 0.02, 0.010
  cost.penetration_weight, cost.penetration_scale_m = 0.25, 0.008
  cost.impact_weight, cost.impact_margin_m, cost.impact_vel_scale_m_s = 0.12, 0.008, 0.25
  cost.hands, cost.hips = [0, 1], [2]
  cost.hip_centers = torch.zeros(1, 3)
  cost.hip_rotations = torch.eye(3)[None]
  cost.hand_points = torch.zeros(2, 1, 3)
  cost.half_box = torch.full((1, 3), 0.025)
  cost.radius = torch.tensor([0.005])
  cost.physical_samples = torch.zeros((), dtype=torch.long)
  cost.physical_under_margin = torch.zeros(2, dtype=torch.long)
  cost.physical_penetration = torch.zeros(2, dtype=torch.long)
  cost.physical_impact = torch.zeros(2, dtype=torch.long)

  # Box surface along +x is at x = 0.030.
  # Row 0: left hand at d=+0.004 (outside margin, inside impact band) moving INWARD (-x) at 0.5 m/s
  # Row 1: left hand at d=+0.004 moving OUTWARD (+x) at 0.5 m/s -> zero penalty
  # Row 2: left hand at d=-0.004 (penetrating) at rest -> penetration + margin penalty
  # Row 3: left hand at d=+0.015 (far) moving inward fast -> zero penalty
  positions = torch.tensor(
    [
      [[0.034, 0, 0], [-0.06, 0, 0], [0, 0, 0]],
      [[0.034, 0, 0], [-0.06, 0, 0], [0, 0, 0]],
      [[0.026, 0, 0], [-0.06, 0, 0], [0, 0, 0]],
      [[0.045, 0, 0], [-0.06, 0, 0], [0, 0, 0]],
    ],
    requires_grad=True,
  )
  orientation = torch.tensor([1.0, 0, 0, 0]).expand(4, 3, 4).clone().requires_grad_()
  lin_vel = torch.tensor(
    [
      [[-0.5, 0, 0], [0, 0, 0], [0, 0, 0]],
      [[+0.5, 0, 0], [0, 0, 0], [0, 0, 0]],
      [[0.0, 0, 0], [0, 0, 0], [0, 0, 0]],
      [[-0.5, 0, 0], [0, 0, 0], [0, 0, 0]],
    ],
    requires_grad=True,
  )
  ang_vel = torch.zeros(4, 3, 3, requires_grad=True)

  loss = cost.penalty(positions, orientation, lin_vel, ang_vel, record_physical=True)
  # Row 0: gate = (0.008 - 0.004) / 0.008 = 0.5, (0.5/0.25)^2 = 4.0 -> 0.12 * 0.5 * 4 = 0.24
  torch.testing.assert_close(loss[0], torch.tensor(0.24), atol=1e-5, rtol=1e-5)
  torch.testing.assert_close(loss[1], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  # Row 2: margin deficit = 0.006/0.01 = 0.6 -> 0.02 * 0.36 = 0.0072; pen = 0.004/0.008 = 0.5 -> 0.25 * 0.25 = 0.0625
  torch.testing.assert_close(loss[2], torch.tensor(0.0697), atol=1e-5, rtol=1e-5)
  torch.testing.assert_close(loss[3], torch.tensor(0.0), atol=1e-6, rtol=1e-6)

  loss.sum().backward()
  assert torch.isfinite(positions.grad).all()
  assert torch.isfinite(lin_vel.grad).all()
  # Row 0 inward velocity should get positive grad on vx (push vx toward >= 0, i.e. away from hip)
  assert lin_vel.grad[0, 0, 0] < 0
  # Row 2 penetrating hand should be pushed outward (+x => negative grad on x)
  assert positions.grad[2, 0, 0] < 0
  report = cost.report()
  assert report["penetration_left_right"] == [1, 0]
  assert report["impact_events_left_right"] == [1, 0]
