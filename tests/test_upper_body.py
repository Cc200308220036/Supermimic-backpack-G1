import math

import torch

from supermimic.tasks.upper_body import UpperBodyPrior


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


def test_upper_body_prior_zero_in_deadzone_and_penalizes_outliers_smoothly():
  joints, bodies = _g1_names()
  prior = UpperBodyPrior(
    joints,
    bodies,
    {
      "outward_weight": 0.08,
      "max_outward_deg": 20.0,
      "elbow_weight": 0.04,
      "elbow_min_deg": 25.0,
      "elbow_max_deg": 72.0,
      "hand_ori_weight": 0.08,
      "palm_inward_min": 0.55,
      "thumb_forward_min": 0.40,
      "wrist_joint_weight": 0.04,
      "max_wrist_roll_deg": 40.0,
      "max_wrist_pitch_deg": 18.0,
      "max_wrist_yaw_deg": 18.0,
      "symmetry_weight": 0.06,
      "symmetry_deadzone_deg": 8.0,
    },
    "cpu",
  )

  q_init = torch.zeros(3, 29)
  q_init[:, 16] = math.radians(12.0)   # left_shoulder_roll
  q_init[:, 23] = math.radians(-12.0)  # right_shoulder_roll
  q_init[:, 18] = math.radians(50.0)   # left_elbow
  q_init[:, 25] = math.radians(50.0)   # right_elbow
  q_init[1, 23] = math.radians(-35.0)
  q_init[1, 18] = math.radians(82.0)
  q_init[1, 19] = math.radians(55.0)
  q_init[2, 15] = math.radians(25.0)
  q_init[2, 22] = math.radians(-25.0)
  q = q_init.clone().requires_grad_(True)

  ori = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(3, len(bodies), 4).clone()
  rot_y90 = torch.tensor([math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0])
  ori[:, bodies.index("left_wrist_yaw_link")] = rot_y90
  ori[:, bodies.index("right_wrist_yaw_link")] = rot_y90
  ori[1, bodies.index("right_wrist_yaw_link")] = torch.tensor([0.0, 0.0, 1.0, 0.0])
  ori.requires_grad_(True)

  cmd = torch.tensor([[0.3, 0.0, 0.0]] * 3)
  cost = prior.penalty(q, ori, cmd)
  torch.testing.assert_close(cost[0], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  torch.testing.assert_close(cost[2], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  assert cost[1] > 0.2

  cost.sum().backward()
  assert torch.isfinite(q.grad).all() and torch.isfinite(ori.grad).all()
  assert q.grad[1, 23] < 0
  assert q.grad[1, 18] > 0
  assert q.grad[1, 19] > 0


def test_upper_body_anti_twist_walking_elbow_centering_and_antiphase_swing():
  joints, bodies = _g1_names()
  prior = UpperBodyPrior(
    joints,
    bodies,
    {
      "outward_weight": 0.08,
      "max_outward_deg": 20.0,
      "shoulder_yaw_weight": 0.08,
      "max_shoulder_yaw_deg": 15.0,
      "elbow_weight": 0.06,
      "elbow_min_deg": 25.0,
      "elbow_max_deg": 66.0,
      "walk_elbow_min_deg": 32.0,
      "walk_elbow_max_deg": 53.0,
      "sh_pitch_mean_weight": 0.10,
      "sh_pitch_mean_min_deg": -4.0,
      "sh_pitch_mean_max_deg": 14.0,
      "arm_swing_weight": 0.12,
      "arm_swing_gain_rad_per_m": 1.1,
      "arm_swing_max_deg": 35.0,
      "arm_swing_deadzone_deg": 6.0,
      "hand_ori_weight": 0.0,
      "wrist_joint_weight": 0.0,
      "symmetry_weight": 0.06,
      "symmetry_deadzone_deg": 8.0,
    },
    "cpu",
  )

  # 4 rows:
  # 0: standing pose (cmd=0) with sh_yaw=-46/+50, elbow=61/65, sh_p=-9/-11 -> 0 penalty!
  # 1: natural anti-phase walk (cmd=0.5, foot_dx=+0.20m -> target diff=+12.6 deg):
  #    left_sh_p=+8, right_sh_p=-5 (mean=+1.5, diff=+13), sh_yaw=-8/+8, elbow=46/46 -> 0 penalty!
  # 2: twisted & biased fast walk (cmd=1.25, foot_dx=-0.30m -> target diff=-18.9 deg):
  #    left_sh_p=0, right_sh_p=-34 (mean=-17, diff=+34!), sh_yaw=+56/-20, elbow=60/60 -> huge penalty!
  # 3: natural slow walk (cmd=0.30, foot_dx=0) with straight elbows=60 deg -> walking elbow penalty only!
  q_init = torch.zeros(4, 29)
  lshp, rshp = joints.index("left_shoulder_pitch_joint"), joints.index("right_shoulder_pitch_joint")
  lshr, rshr = joints.index("left_shoulder_roll_joint"), joints.index("right_shoulder_roll_joint")
  lshy, rshy = joints.index("left_shoulder_yaw_joint"), joints.index("right_shoulder_yaw_joint")
  lelb, relb = joints.index("left_elbow_joint"), joints.index("right_elbow_joint")

  q_init[:, lshr], q_init[:, rshr] = math.radians(12.0), math.radians(-12.0)
  # Row 0: standing
  q_init[0, lshp], q_init[0, rshp] = math.radians(-8.8), math.radians(-11.5)
  q_init[0, lshy], q_init[0, rshy] = math.radians(-45.8), math.radians(49.9)
  q_init[0, lelb], q_init[0, relb] = math.radians(61.3), math.radians(65.7)
  # Row 1: natural anti-phase walk
  q_init[1, lshp], q_init[1, rshp] = math.radians(8.0), math.radians(-5.0)
  q_init[1, lshy], q_init[1, rshy] = math.radians(-8.0), math.radians(8.0)
  q_init[1, lelb], q_init[1, relb] = math.radians(46.0), math.radians(46.0)
  # Row 2: twisted + right arm stuck forward
  q_init[2, lshp], q_init[2, rshp] = math.radians(0.0), math.radians(-34.0)
  q_init[2, lshy], q_init[2, rshy] = math.radians(56.0), math.radians(-20.0)
  q_init[2, lelb], q_init[2, relb] = math.radians(60.0), math.radians(60.0)
  # Row 3: straight elbows during walk
  q_init[3, lshp], q_init[3, rshp] = math.radians(4.0), math.radians(4.0)
  q_init[3, lshy], q_init[3, rshy] = math.radians(0.0), math.radians(0.0)
  q_init[3, lelb], q_init[3, relb] = math.radians(60.0), math.radians(60.0)
  q = q_init.clone().requires_grad_(True)

  lf, rf = bodies.index("left_ankle_roll_link"), bodies.index("right_ankle_roll_link")
  pos_init = torch.zeros(4, len(bodies), 3)
  pos_init[1, lf, 0], pos_init[1, rf, 0] = 0.10, -0.10   # foot_dx = +0.20 m
  pos_init[2, lf, 0], pos_init[2, rf, 0] = -0.15, 0.15   # foot_dx = -0.30 m
  pos = pos_init.clone().requires_grad_(True)

  ori = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(4, len(bodies), 4).clone()
  cmd = torch.tensor([
    [0.0, 0.0, 0.0],
    [0.5, 0.0, 0.0],
    [1.25, 0.0, 0.0],
    [0.3, 0.0, 0.0],
  ])

  cost = prior.penalty(q, ori, cmd, pos, record_physical=True)
  torch.testing.assert_close(cost[0], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  torch.testing.assert_close(cost[1], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  assert cost[2] > 0.8
  assert cost[3] > 0.02

  cost.sum().backward()
  assert torch.isfinite(q.grad).all()
  # foot_dx is detached -> arm_swing must NEVER pull foot positions!
  assert pos.grad is None or torch.allclose(pos.grad, torch.zeros_like(pos.grad))
  # Row 2 right_sh_p (-34 deg, way too forward) must be pushed positive (grad < 0)
  assert q.grad[2, rshp] < 0
  # Row 2 left_sh_yaw (+56 deg) must be pushed down (grad > 0)
  assert q.grad[2, lshy] > 0
  # Row 3 elbows (60 deg > 53 deg) must be pushed down toward 53 deg (grad > 0)
  assert q.grad[3, lelb] > 0 and q.grad[3, relb] > 0

  rep = prior.report()
  assert rep["physical_moving_samples"] == 3
  assert rep["sh_yaw_excess_fraction"] == round(1 / 3, 6)
  assert 50.0 < rep["mean_moving_elbow_deg"] < 60.0


def test_upper_body_decouples_running_flexed_elbows_from_walking():
  joints, bodies = _g1_names()
  prior = UpperBodyPrior(
    joints,
    bodies,
    {
      "elbow_weight": 0.06,
      "elbow_min_deg": 25.0,
      "elbow_max_deg": 66.0,
      "walk_elbow_min_deg": 32.0,
      "walk_elbow_max_deg": 53.0,
      "run_elbow_min_deg": -50.0,
      "run_elbow_max_deg": 35.0,
      "run_speed_start_m_s": 0.65,
      "run_speed_end_m_s": 1.25,
      "run_thumb_weight_scale": 0.25,
      "hand_ori_weight": 0.08,
    },
    "cpu",
  )
  lelb, relb = joints.index("left_elbow_joint"), joints.index("right_elbow_joint")
  q = torch.zeros(3, 29)
  # Row 0: walking (0.30 m/s) with athletic running elbow -35 deg -> penalized (too bent for slow walk)
  # Row 1: running (1.50 m/s) with athletic running elbow -35 deg -> 0 elbow penalty!
  # Row 2: running (1.50 m/s) with stiff straight walking elbow +55 deg -> penalized (> +35 deg)
  q[0, lelb], q[0, relb] = math.radians(-35.0), math.radians(-35.0)
  q[1, lelb], q[1, relb] = math.radians(-35.0), math.radians(-35.0)
  q[2, lelb], q[2, relb] = math.radians(55.0), math.radians(55.0)
  ori = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(3, len(bodies), 4).clone()
  rot_y90 = torch.tensor([math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0])
  ori[:, bodies.index("left_wrist_yaw_link")] = rot_y90
  ori[:, bodies.index("right_wrist_yaw_link")] = rot_y90
  cmd = torch.tensor([[0.30, 0.0, 0.0], [1.50, 0.0, 0.0], [1.50, 0.0, 0.0]])
  cost = prior.penalty(q, ori, cmd)
  assert cost[0] > 0.5
  torch.testing.assert_close(cost[1], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  assert cost[2] > 0.15


def test_upper_body_elbow_symmetry_prior():
  joints, bodies = _g1_names()
  prior = UpperBodyPrior(
    joints,
    bodies,
    {
      "elbow_sym_weight": 0.08,
      "elbow_sym_deadzone_deg": 8.0,
      "symmetry_scale_rad": 0.20,
    },
    "cpu",
  )
  lelb, relb = joints.index("left_elbow_joint"), joints.index("right_elbow_joint")
  q_init = torch.zeros(3, 29)
  # Row 0: symmetric running elbows (-30 vs -24, diff 6 deg <= 8 deg deadzone) -> 0 cost
  q_init[0, lelb], q_init[0, relb] = math.radians(-30.0), math.radians(-24.0)
  # Row 1: asymmetric running elbows (-31 vs +25, diff 56 deg) on straight run -> penalized!
  q_init[1, lelb], q_init[1, relb] = math.radians(-31.0), math.radians(25.0)
  # Row 2: same asymmetry but actively turning (wz=0.6) -> skipped (0 cost)
  q_init[2, lelb], q_init[2, relb] = math.radians(-31.0), math.radians(25.0)
  q = q_init.clone().requires_grad_(True)

  ori = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(3, len(bodies), 4).clone()
  cmd = torch.tensor([[1.5, 0.0, 0.0], [1.5, 0.0, 0.0], [0.5, 0.0, 0.6]])
  cost = prior.penalty(q, ori, cmd)
  torch.testing.assert_close(cost[0], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  assert cost[1] > 0.20
  torch.testing.assert_close(cost[2], torch.tensor(0.0), atol=1e-6, rtol=1e-6)

  cost.sum().backward()
  assert q.grad[1, lelb] < 0 and q.grad[1, relb] > 0
  rep = prior.report()
  assert rep["elbow_sym_weight"] == 0.08
