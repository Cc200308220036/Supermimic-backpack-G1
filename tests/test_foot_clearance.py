from pathlib import Path

import mujoco
import torch

from supermimic.tasks.foot_clearance import FootClearancePrior


def _g1_model_and_bodies():
  xml = Path("/home/jeir/cyw/SuperMimic_ws/g1_backpack_mjlab/xmls/g1.xml")
  robot_spec = mujoco.MjSpec.from_file(str(xml))
  scene = mujoco.MjSpec()
  scene.attach(robot_spec, prefix="robot/", site=scene.worldbody.add_site())
  model = scene.compile()
  bodies = [
    "pelvis", "left_ankle_roll_link", "right_ankle_roll_link", "torso_link",
  ]
  return model, bodies


def test_foot_clearance_prior_zero_for_stand_planted_and_lifted_penalizes_drag():
  model, bodies = _g1_model_and_bodies()
  prior = FootClearancePrior(
    bodies,
    model,
    {
      "min_cmd_speed": 0.08,
      "drag_weight": 0.25,
      "drag_height_m": 0.022,
      "drag_speed_m_s": 0.05,
      "drag_speed_scale_m_s": 0.15,
      "lift_weight": 0.12,
      "lift_base_m": 0.020,
      "lift_speed_gain": 0.03,
      "lift_max_m": 0.045,
      "lift_speed_m_s": 0.05,
      "lift_speed_temp_m_s": 0.10,
      "lift_scale_m": 0.015,
    },
    "cpu",
  )

  # Find exact ankle_roll_link z that gives sole height = 0 when quat = identity
  ori = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(4, len(bodies), 4).clone()
  zero_pos = torch.zeros(1, len(bodies), 3)
  sole_offset = -prior.heights(zero_pos, ori[:1])[0]  # positive ~0.035 m

  lf, rf = bodies.index("left_ankle_roll_link"), bodies.index("right_ankle_roll_link")
  # 4 rows:
  # 0: standing (cmd=0), feet at z=0 even with small speed -> 0 penalty
  # 1: moving (cmd=0.30), left foot planted (h=0, v=0.01), right foot cleanly lifted (h=35mm, v=0.40) -> 0 penalty
  # 2: moving (cmd=0.20), left foot planted (h=0, v=0.01), right foot dragging (h=3mm, v=0.25) -> strong penalty
  # 3: moving (cmd=0.10), right foot skimming at h=12mm, v=0.18 (< h_target=23mm) -> moderate penalty
  pos_init = torch.zeros(4, len(bodies), 3)
  pos_init[:, lf, 2] = sole_offset[0]
  pos_init[:, rf, 2] = sole_offset[1]
  pos_init[1, rf, 2] += 0.035
  pos_init[2, rf, 2] += 0.003
  pos_init[3, rf, 2] += 0.012
  pos = pos_init.clone().requires_grad_(True)

  vel = torch.zeros(4, len(bodies), 3)
  vel[0, rf, 0] = 0.25
  vel[1, lf, 0], vel[1, rf, 0] = 0.01, 0.40
  vel[2, lf, 0], vel[2, rf, 0] = 0.01, 0.25
  vel[3, lf, 0], vel[3, rf, 0] = 0.01, 0.18

  cmd = torch.tensor([
    [0.0, 0.0, 0.0],
    [0.30, 0.0, 0.0],
    [0.20, 0.0, 0.0],
    [0.10, 0.0, 0.0],
  ])

  cost = prior.penalty(pos, ori, vel, cmd, record_physical=True)
  torch.testing.assert_close(cost[0], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  torch.testing.assert_close(cost[1], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  assert cost[2] > 0.20
  assert 0.02 < cost[3] < cost[2]

  cost.sum().backward()
  assert torch.isfinite(pos.grad).all()
  # Dragging right foot on row 2 & 3 must get negative d(cost)/dz -> pushing z UP!
  assert pos.grad[2, rf, 2] < 0
  assert pos.grad[3, rf, 2] < 0
  # Planted left foot on row 2 (v=0.01 <= 0.05) should have near-zero lift grad compared to dragging foot
  assert abs(pos.grad[2, lf, 2]) < 0.1 * abs(pos.grad[2, rf, 2])

  rep = prior.report()
  assert rep["physical_moving_steps"] == 3
  assert rep["physical_moving_feet"] == 3
  assert rep["drag_fraction"] == round(2 / 3, 6)
  assert abs(rep["mean_moving_foot_height_mm"] - (35.0 + 3.0 + 12.0) / 3.0) < 0.2


def test_foot_clearance_decays_drag_penalty_at_running_speeds():
  model, bodies = _g1_model_and_bodies()
  prior = FootClearancePrior(
    bodies,
    model,
    {
      "min_cmd_speed": 0.08,
      "drag_weight": 0.25,
      "drag_height_m": 0.022,
      "drag_speed_m_s": 0.05,
      "drag_speed_scale_m_s": 0.15,
      "drag_high_speed_start_m_s": 0.55,
      "drag_high_speed_end_m_s": 0.95,
      "drag_high_speed_scale": 0.0,
      "lift_weight": 0.0,
    },
    "cpu",
  )
  ori = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(3, len(bodies), 4).clone()
  sole_offset = -prior.heights(torch.zeros(1, len(bodies), 3), ori[:1])[0]
  lf, rf = bodies.index("left_ankle_roll_link"), bodies.index("right_ankle_roll_link")
  pos = torch.zeros(3, len(bodies), 3)
  pos[:, lf, 2] = sole_offset[0]
  pos[:, rf, 2] = sole_offset[1] + 0.004
  vel = torch.zeros(3, len(bodies), 3)
  vel[:, rf, 0] = 0.40
  cmd = torch.tensor([[0.30, 0.0, 0.0], [0.75, 0.0, 0.0], [1.25, 0.0, 0.0]])
  cost = prior.penalty(pos, ori, vel, cmd)
  assert cost[0] > 0.30
  assert 0.4 * cost[0] < cost[1] < 0.6 * cost[0]
  torch.testing.assert_close(cost[2], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
