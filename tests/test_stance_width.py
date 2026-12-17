import math

import torch

from supermimic.tasks.stance_width import StanceWidthPrior
from supermimic.tasks.velocity import velocity_score


def _g1_names():
  joints = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
  ]
  bodies = [
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
    "torso_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
  ]
  return joints, bodies


def _quat_z(deg: float) -> torch.Tensor:
  half = math.radians(deg) * 0.5
  return torch.tensor([math.cos(half), 0.0, 0.0, math.sin(half)])


def test_stance_width_prior_deadzone_yaw_invariance_and_adduction_grad():
  joints, bodies = _g1_names()
  prior = StanceWidthPrior(
    joints,
    bodies,
    {
      "width_weight": 0.25,
      "min_width_m": 0.18,
      "turn_min_width_m": 0.11,
      "width_scale_m": 0.03,
      "adduction_weight": 0.08,
      "max_adduction_deg": 5.0,
      "adduction_scale_rad": 0.08,
    },
    "cpu",
  )

  pos_init = torch.zeros(5, len(bodies), 3)
  lf, rf = bodies.index("left_ankle_roll_link"), bodies.index("right_ankle_roll_link")
  lk, rk = bodies.index("left_knee_link"), bodies.index("right_knee_link")
  pos_init[0, lf, 1], pos_init[0, rf, 1] = 0.11, -0.11
  pos_init[0, lk, 1], pos_init[0, rk, 1] = 0.12, -0.12
  pos_init[1, lf, 0], pos_init[1, rf, 0] = -0.05, 0.05
  pos_init[1, lk, 0], pos_init[1, rk, 0] = -0.08, 0.08
  pos_init[2, lf, 1], pos_init[2, rf, 1] = 0.07, -0.07
  pos_init[3, lf, 1], pos_init[3, rf, 1] = 0.03, -0.03
  pos_init[4, lf, 1], pos_init[4, rf, 1] = 0.1375, -0.1375
  pos_init[4, lk, 1], pos_init[4, rk, 1] = 0.133, -0.133
  pos = pos_init.clone().requires_grad_(True)

  ori = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(5, len(bodies), 4).clone()
  ori[1, bodies.index("pelvis")] = _quat_z(90.0)

  q_init = torch.zeros(5, 29)
  lhr, rhr = joints.index("left_hip_roll_joint"), joints.index("right_hip_roll_joint")
  q_init[0, lhr], q_init[0, rhr] = math.radians(3.0), math.radians(-3.0)
  q_init[1, lhr], q_init[1, rhr] = math.radians(-12.0), math.radians(12.0)
  q_init[2, lhr], q_init[2, rhr] = math.radians(-12.0), math.radians(12.0)
  q_init[4, lhr], q_init[4, rhr] = math.radians(7.0), math.radians(-5.0)
  q = q_init.clone().requires_grad_(True)

  cmd = torch.tensor([
    [0.3, 0.0, 0.0],
    [0.3, 0.0, 0.0],
    [0.0, 0.5, 0.0],
    [0.0, 0.5, 0.0],
    [0.0, 0.0, 0.0],
  ])

  cost = prior.penalty(q, pos, ori, cmd, record_physical=True)
  torch.testing.assert_close(cost[0], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  torch.testing.assert_close(cost[2], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  torch.testing.assert_close(cost[4], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  assert cost[1] > 0.6
  assert cost[3] > 0.25

  cost.sum().backward()
  assert torch.isfinite(q.grad).all() and torch.isfinite(pos.grad).all()
  assert q.grad[1, lhr] < 0
  assert q.grad[1, rhr] > 0
  assert pos.grad[1, lf, 0] > 0
  assert pos.grad[1, rf, 0] < 0

  rep = prior.report()
  assert rep["physical_samples"] == 5
  assert rep["physical_straight_samples"] == 3
  assert rep["narrow_fraction"] == round(1 / 3, 6)
  assert rep["collision_fraction"] == round(2 / 5, 6)
  assert abs(rep["mean_straight_width_cm"] - (22.0 + 10.0 + 27.5) / 3.0) < 0.05


def test_stance_prior_blocks_duck_foot_o_leg_and_asymmetry_on_straight_only():
  joints, bodies = _g1_names()
  prior = StanceWidthPrior(
    joints,
    bodies,
    {
      "width_weight": 0.25,
      "min_width_m": 0.18,
      "turn_min_width_m": 0.11,
      "width_scale_m": 0.03,
      "adduction_weight": 0.08,
      "max_adduction_deg": 5.0,
      "abduction_weight": 0.08,
      "max_abduction_deg": 10.0,
      "hip_yaw_weight": 0.15,
      "max_hip_yaw_deg": 14.0,
      "foot_yaw_weight": 0.10,
      "max_foot_yaw_deg": 15.0,
      "knee_bow_weight": 0.12,
      "max_knee_excess_m": 0.04,
      "leg_sym_weight": 0.05,
      "leg_sym_deadzone_deg": 8.0,
    },
    "cpu",
  )

  # 4 rows:
  # 0: standing pose (dy=27.5cm, knee_dy=26.6cm, hip_roll=+7/-5 deg, hip_yaw=+13/-13 deg, foot_yaw=±13 deg) -> 0
  # 1: clean straight walk (dy=21cm, knee_dy=24cm, hip_roll=+3/-3, hip_yaw=+10/-10, foot_yaw=±10, pelvis yaw=+90) -> 0
  # 2: O-leg + duck-foot (dy=20cm, knee_dy=30cm, hip_roll=+15/-22, hip_yaw=+45/-80, foot_yaw=+45/-80) -> huge penalty
  # 3: same O-leg/duck-foot pose while turning (wz=0.5) with dy=20cm -> 0 penalty (turn freedom preserved!)
  lf, rf = bodies.index("left_ankle_roll_link"), bodies.index("right_ankle_roll_link")
  lk, rk = bodies.index("left_knee_link"), bodies.index("right_knee_link")
  pelvis = bodies.index("pelvis")

  pos_init = torch.zeros(4, len(bodies), 3)
  pos_init[0, lf, 1], pos_init[0, rf, 1] = 0.1375, -0.1375
  pos_init[0, lk, 1], pos_init[0, rk, 1] = 0.133, -0.133
  # Row 1: pelvis rotated +90 deg -> +Y_pelvis is -X_world
  pos_init[1, lf, 0], pos_init[1, rf, 0] = -0.105, 0.105
  pos_init[1, lk, 0], pos_init[1, rk, 0] = -0.120, 0.120
  # Row 2 & 3: dy=20 cm, knee_dy=30 cm (10 cm bow excess!)
  for r in (2, 3):
    pos_init[r, lf, 1], pos_init[r, rf, 1] = 0.10, -0.10
    pos_init[r, lk, 1], pos_init[r, rk, 1] = 0.15, -0.15
  pos = pos_init.clone().requires_grad_(True)

  ori_init = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(4, len(bodies), 4).clone()
  ori_init[0, lf], ori_init[0, rf] = _quat_z(13.0), _quat_z(-13.0)
  ori_init[1, pelvis] = _quat_z(90.0)
  ori_init[1, lf], ori_init[1, rf] = _quat_z(100.0), _quat_z(80.0)  # ±10 deg relative to 90 deg pelvis
  for r in (2, 3):
    ori_init[r, lf], ori_init[r, rf] = _quat_z(45.0), _quat_z(-80.0)
  ori = ori_init.clone().requires_grad_(True)

  q_init = torch.zeros(4, 29)
  lhr, rhr = joints.index("left_hip_roll_joint"), joints.index("right_hip_roll_joint")
  lhy, rhy = joints.index("left_hip_yaw_joint"), joints.index("right_hip_yaw_joint")
  q_init[0, lhr], q_init[0, rhr] = math.radians(7.0), math.radians(-5.0)
  q_init[0, lhy], q_init[0, rhy] = math.radians(13.0), math.radians(-13.0)
  q_init[1, lhr], q_init[1, rhr] = math.radians(3.0), math.radians(-3.0)
  q_init[1, lhy], q_init[1, rhy] = math.radians(10.0), math.radians(-10.0)
  for r in (2, 3):
    q_init[r, lhr], q_init[r, rhr] = math.radians(15.0), math.radians(-22.0)
    q_init[r, lhy], q_init[r, rhy] = math.radians(45.0), math.radians(-80.0)
  q = q_init.clone().requires_grad_(True)

  cmd = torch.tensor([
    [0.0, 0.0, 0.0],
    [0.3, 0.0, 0.0],
    [0.3, 0.0, 0.0],
    [0.0, 0.0, 0.5],
  ])

  cost = prior.penalty(q, pos, ori, cmd, record_physical=True)
  torch.testing.assert_close(cost[0], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  torch.testing.assert_close(cost[1], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  torch.testing.assert_close(cost[3], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  assert cost[2] > 2.0

  cost.sum().backward()
  assert torch.isfinite(q.grad).all() and torch.isfinite(pos.grad).all() and torch.isfinite(ori.grad).all()
  # Row 2 gradients must pull outward hip_roll & hip_yaw back toward 0 and narrow knee_dy
  assert q.grad[2, lhr] > 0   # +15 deg -> decrease
  assert q.grad[2, rhr] < 0   # -22 deg -> increase toward 0
  assert q.grad[2, lhy] > 0   # +45 deg -> decrease
  assert q.grad[2, rhy] < 0   # -80 deg -> increase toward 0
  assert pos.grad[2, lk, 1] > 0  # left knee +15 cm -> pull inward
  assert pos.grad[2, rk, 1] < 0  # right knee -15 cm -> pull inward

  rep = prior.report()
  assert rep["physical_straight_samples"] == 3
  assert rep["hip_yaw_excess_fraction"] == round(1 / 3, 6)
  assert rep["knee_bow_fraction"] == round(1 / 3, 6)
  assert rep["mean_abs_hip_yaw_deg"] > 20.0
  assert rep["mean_knee_excess_cm"] > 3.0


def test_stance_width_decouples_narrow_single_track_running_from_walking():
  joints, bodies = _g1_names()
  prior = StanceWidthPrior(
    joints,
    bodies,
    {
      "width_weight": 0.25,
      "min_width_m": 0.18,
      "run_min_width_m": 0.10,
      "run_width_start_m_s": 0.60,
      "run_width_end_m_s": 1.25,
      "turn_min_width_m": 0.10,
      "width_scale_m": 0.03,
    },
    "cpu",
  )
  lf, rf = bodies.index("left_ankle_roll_link"), bodies.index("right_ankle_roll_link")
  pos = torch.zeros(3, len(bodies), 3)
  # All 3 rows have narrow running stance dy = 11 cm:
  # row 0: slow walk 0.30 m/s -> penalized (< 18 cm)
  # row 1: high-speed run 1.50 m/s -> 0 penalty (>= 10 cm single-track run!)
  # row 2: ultra-narrow 6 cm at 1.50 m/s -> still penalized (< 10 cm anti-collision!)
  pos[0, lf, 1], pos[0, rf, 1] = 0.055, -0.055
  pos[1, lf, 1], pos[1, rf, 1] = 0.055, -0.055
  pos[2, lf, 1], pos[2, rf, 1] = 0.030, -0.030
  ori = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(3, len(bodies), 4).clone()
  q = torch.zeros(3, 29)
  cmd = torch.tensor([[0.30, 0.0, 0.0], [1.50, 0.0, 0.0], [1.50, 0.0, 0.0]])
  cost = prior.penalty(q, pos, ori, cmd)
  assert cost[0] > 0.35
  torch.testing.assert_close(cost[1], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  assert cost[2] > 0.15


def test_velocity_score_configurable_torso_roll_weight():
  state = torch.zeros(2, 15)
  state[:, 2] = 0.8
  half = math.radians(5.0)
  state[:, 3] = math.cos(half)
  state[:, 4] = math.sin(half)
  zero = torch.zeros(2, 1)

  def fk(pos, quat, joint, linear, angular, joint_vel):
    return pos[:, None], quat[:, None], linear[:, None], angular[:, None]

  r_default, _ = velocity_score(
    state, zero, zero, torch.zeros(2, 3), torch.tensor([[-1.0, 1.0]]), fk, 0
  )
  r_reduced, _ = velocity_score(
    state, zero, zero, torch.zeros(2, 3), torch.tensor([[-1.0, 1.0]]), fk, 0,
    torso_roll_weight=1.5,
  )
  sin_sq = math.sin(math.radians(10.0)) ** 2
  torch.testing.assert_close(r_reduced - r_default, torch.full((2,), (4.0 - 1.5) * sin_sq), atol=1e-5, rtol=1e-5)
