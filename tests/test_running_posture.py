import math
from pathlib import Path

import mujoco
import torch

from supermimic.tasks.running_posture import RunningPosturePrior
from supermimic.tasks.velocity import velocity_score


def _g1_model_joints_bodies():
  xml = Path("/home/jeir/cyw/SuperMimic_ws/g1_backpack_mjlab/xmls/g1.xml")
  robot_spec = mujoco.MjSpec.from_file(str(xml))
  scene = mujoco.MjSpec()
  scene.attach(robot_spec, prefix="robot/", site=scene.worldbody.add_site())
  model = scene.compile()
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
    "pelvis", "left_ankle_roll_link", "right_ankle_roll_link", "torso_link",
  ]
  return model, joints, bodies


def _quat_pitch_y(deg: float) -> torch.Tensor:
  half = math.radians(deg) * 0.5
  return torch.tensor([math.cos(half), 0.0, math.sin(half), 0.0])


def test_running_posture_prior_zero_for_walk_and_upright_run_penalizes_crouch():
  model, joints, bodies = _g1_model_joints_bodies()
  prior = RunningPosturePrior(
    joints,
    bodies,
    model,
    {
      "pelvis_height_weight": 0.30,
      "pelvis_min_z_base_m": 0.735,
      "pelvis_min_z_speed_drop": 0.008,
      "pelvis_min_z_floor_m": 0.718,
      "pelvis_z_scale_m": 0.03,
      "torso_pitch_weight": 0.25,
      "max_pitch_base_deg": 12.0,
      "max_pitch_speed_gain_deg": 5.0,
      "max_pitch_cap_deg": 22.0,
      "max_back_pitch_deg": 8.0,
      "pitch_scale_rad": 0.12,
      "stance_knee_weight": 0.18,
      "stance_knee_min_cmd_m_s": 0.60,
      "stance_knee_ramp_m_s": 0.20,
      "max_stance_knee_deg": 45.0,
      "stance_knee_scale_rad": 0.18,
    },
    "cpu",
  )

  pelvis = bodies.index("pelvis")
  torso = bodies.index("torso_link")
  lf = bodies.index("left_ankle_roll_link")
  rf = bodies.index("right_ankle_roll_link")
  lkn = joints.index("left_knee_joint")
  rkn = joints.index("right_knee_joint")

  ori_id = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(1, len(bodies), 4)
  sole_offset = -prior.heights(torch.zeros(1, len(bodies), 3), ori_id)[0]

  # 5 rows:
  # 0: standing (cmd=0, pz=0.775, pitch=5 deg, knees=12 deg) -> 0
  # 1: slow walk (cmd=0.30, pz=0.775, pitch=10 deg, stance knee=55 deg < speed gate) -> 0
  # 2: upright athletic run like 000250 (cmd=2.0, pz=0.733 >= 0.719, pitch=21 deg <= 22 deg,
  #    left planted knee=41 deg <= 45 deg, right lifted h=90mm knee=95 deg) -> 0!
  # 3: crouch-run like old step-3000 (cmd=1.25, pz=0.642, pitch=31 deg, left planted knee=76 deg) -> strong penalty!
  # 4: backward lean (cmd=0.30, pz=0.775, pitch=-15 deg < -8 deg) -> pitch penalty!
  pos_init = torch.zeros(5, len(bodies), 3)
  pos_init[:, lf, 2] = sole_offset[0]
  pos_init[:, rf, 2] = sole_offset[1]
  pos_init[0, pelvis, 2] = 0.775
  pos_init[1, pelvis, 2] = 0.775
  pos_init[2, pelvis, 2] = 0.733
  pos_init[2, rf, 2] += 0.090  # right foot in swing!
  pos_init[3, pelvis, 2] = 0.642
  pos_init[3, rf, 2] += 0.070  # right foot in swing, left foot planted
  pos_init[4, pelvis, 2] = 0.775
  pos = pos_init.clone().requires_grad_(True)

  ori_init = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(5, len(bodies), 4).clone()
  ori_init[0, torso] = _quat_pitch_y(5.0)
  ori_init[1, torso] = _quat_pitch_y(10.0)
  ori_init[2, torso] = _quat_pitch_y(21.0)
  ori_init[3, torso] = _quat_pitch_y(31.0)
  ori_init[4, torso] = _quat_pitch_y(-15.0)
  ori = ori_init.clone().requires_grad_(True)

  q_init = torch.zeros(5, 29)
  q_init[0, lkn], q_init[0, rkn] = math.radians(12.0), math.radians(12.0)
  q_init[1, lkn], q_init[1, rkn] = math.radians(55.0), math.radians(25.0)
  q_init[2, lkn], q_init[2, rkn] = math.radians(41.0), math.radians(95.0)
  q_init[3, lkn], q_init[3, rkn] = math.radians(76.0), math.radians(115.0)
  q_init[4, lkn], q_init[4, rkn] = math.radians(20.0), math.radians(20.0)
  q = q_init.clone().requires_grad_(True)

  cmd = torch.tensor([
    [0.0, 0.0, 0.0],
    [0.30, 0.0, 0.0],
    [2.00, 0.0, 0.0],
    [1.25, 0.0, 0.0],
    [0.30, 0.0, 0.0],
  ])

  cost = prior.penalty(q, pos, ori, cmd, record_physical=True)
  torch.testing.assert_close(cost[0], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  torch.testing.assert_close(cost[1], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  torch.testing.assert_close(cost[2], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
  assert cost[3] > 1.2
  assert cost[4] > 0.05

  cost.sum().backward()
  assert torch.isfinite(q.grad).all() and torch.isfinite(pos.grad).all() and torch.isfinite(ori.grad).all()
  # Row 3 pelvis z (0.642m) must be pulled UP (grad < 0)
  assert pos.grad[3, pelvis, 2] < 0
  # Row 3 planted left knee (76 deg) must be pushed toward extension (grad > 0), swing right knee gets 0!
  assert q.grad[3, lkn] > 0
  torch.testing.assert_close(q.grad[3, rkn], torch.tensor(0.0), atol=1e-6, rtol=1e-6)

  rep = prior.report()
  assert rep["physical_samples"] == 5
  assert rep["high_speed_samples"] == 2
  assert rep["crouch_fraction"] == round(1 / 5, 6)
  assert rep["pitch_excess_fraction"] == round(2 / 5, 6)
  assert rep["stance_knee_excess_fraction"] == round(1 / 5, 6)


def test_velocity_score_integrates_running_posture_prior():
  model, joints, bodies = _g1_model_joints_bodies()
  prior = RunningPosturePrior(
    joints,
    bodies,
    model,
    {"pelvis_height_weight": 0.30, "pelvis_min_z_base_m": 0.735, "pelvis_min_z_floor_m": 0.718},
    "cpu",
  )

  def fake_fk(root_pos, root_quat, joint, linear, angular, joint_vel):
    b = len(root_pos)
    pos = torch.zeros(b, len(bodies), 3, device=root_pos.device)
    pos[:, 0, :] = root_pos
    ori = torch.tensor([1.0, 0.0, 0.0, 0.0], device=root_pos.device).expand(b, len(bodies), 4).clone()
    vel = torch.zeros_like(pos)
    rates = torch.zeros_like(pos)
    return pos, ori, vel, rates

  n = 29
  state = torch.zeros(2, 7 + n + 3 + 3 + n)
  state[0, 2] = 0.76
  state[1, 2] = 0.64  # crouched
  state[:, 3] = 1.0
  action = torch.zeros(2, n)
  limits = torch.tensor([[-3.0, 3.0]] * n)
  cmd = torch.tensor([[1.25, 0.0, 0.0], [1.25, 0.0, 0.0]])

  r_base, _ = velocity_score(state, action, action, cmd, limits, fake_fk, bodies.index("torso_link"))
  r_guard, _ = velocity_score(
    state, action, action, cmd, limits, fake_fk, bodies.index("torso_link"),
    running_posture_prior=prior,
  )
  torch.testing.assert_close(r_guard[0], r_base[0], atol=1e-6, rtol=1e-6)
  assert r_guard[1] < r_base[1] - 0.5
