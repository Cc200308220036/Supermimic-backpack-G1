"""从真实采集序列核对站姿起步，以及同一序列进入手臂损失和优化器的结果。"""

import json
from pathlib import Path

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse


def check_standing_start(runner):
  cmd = runner.motion_cmd
  arm = cmd.start_arms
  actor = runner.policy_learner.actor
  nav = cmd.navigation
  origin = runner.env.unwrapped.common_step_counter
  rows = nav.stance_cycle(origin).nonzero().flatten() + cmd.motion_count
  if not len(rows):
    raise RuntimeError("小批量初次重置没有抽中站姿")
  pos, quat, joints = cmd.stance
  zero = torch.zeros_like(joints)
  default = cmd.robot.data.default_joint_pos[rows[0]]
  gravity = quat_apply_inverse(quat, quat.new_tensor([0, 0, -1]))
  expected = torch.cat((gravity, zero[:3], joints - default, zero, zero))
  torch.testing.assert_close(runner._sim_history[rows], expected.expand(len(rows), 10, -1), atol=2e-5, rtol=0)
  assert torch.count_nonzero(runner.action_manager.action[rows]) == 0
  state = runner.env.get_observations()["full_state"][rows]
  torch.testing.assert_close(state, torch.cat((pos, quat, joints, zero[:6], zero)).expand_as(state), atol=2e-5, rtol=0)

  total = arm.hold + arm.ramp
  history = []
  frames = []
  wrist_ids = [arm.ids.index(i) for i in arm.wrists]

  def capture(inputs, state, phase, valid, angles, frame, target, actual):
    i = len(frames)
    goal = inputs["goal_velocity"][rows]
    history.append(inputs["history"][rows].clone())
    frames.append(torch.cat((
      cmd.age[rows, None], phase[rows, None], valid[rows, None], goal,
      frame[rows, None], target[rows].rad2deg(), actual[rows].rad2deg(),
      angles[rows][:, wrist_ids].rad2deg(),
    ), dim=1))
    if i == 0:
      torch.testing.assert_close(angles[rows], arm.relaxed.expand(len(rows), -1))
  for _ in range(total):
    runner.step(trace_start=capture)

  frames = torch.stack(frames)
  continuous = (frames[:, :, 0] == torch.arange(total, device=rows.device)[:, None]).all(0)
  has_ramp_reference = bool(arm.frames.numel())
  valid_ramp = frames[arm.hold:, :, 2] > 0
  eligible = continuous & (valid_ramp.any(0) if has_ramp_reference else ~valid_ramp.any(0))
  if not eligible.any():
    raise RuntimeError(f"缺少符合当前起步参考配置的完整序列，分阶段统计 {arm.report(actor.start_counts)}")
  col = int(eligible.nonzero()[0, 0])
  row = int(rows[col])
  seq = frames[:, col]
  assert seq[:arm.hold, 2].all() and (seq[:, 4:6] == 0).all()
  assert (seq[:arm.hold, 1] == 1).all() and (seq[arm.hold:, 1] == 2).all()
  gear = seq[-1, 3]
  if nav.palm_routes:
    assert 0.15 <= gear <= 0.30
  else:
    assert any(torch.isclose(gear, gear.new_tensor(g)) for g in (0.30, 0.50, 0.75))
  curve = (torch.arange(total, device=rows.device) - arm.hold + 1).clamp(0, arm.ramp) / arm.ramp
  torch.testing.assert_close(seq[:, 3], gear * curve)
  hist = torch.stack(history)[:, col]
  torch.testing.assert_close(hist[1:, :-1], hist[:-1, 1:], rtol=0, atol=0)
  assert hist[arm.hold].diff(dim=0).abs().max() > 0
  ramp_slot = arm.hold
  if has_ramp_reference:
    ramp_slot += int(valid_ramp[:, col].nonzero()[0])
  else:
    assert (seq[arm.hold:, 6] == -1).all()

  # 两类样本均来自上面真实运行的序列；保留前半批动作任务的位置布局。
  batch_size = runner.cfg.policy.batch_size
  half = batch_size // 2
  envs = torch.arange(batch_size, device=rows.device) % cmd.motion_count
  envs[half:] = row
  slots = torch.full_like(envs, arm.hold - 1)
  slots[half + half // 2:] = ramp_slot
  buf = runner.replay_buffer
  windows, pad = buf.sample_causal(10, batch_size, env_indices=envs, slots=slots)
  batch = windows[:, -1].set("sensor_window", windows["actor_obs"]).set("pad_mask", pad)
  runner.external_matcher.attach(batch)
  obs = runner.wm_env.reset(batch)
  torch.testing.assert_close(obs["history"][half:], hist[slots[half:]], rtol=0, atol=0)
  predicted = actor(obs)
  if actor.standing_wrist_fraction:
    student = predicted[half:, actor.arm_ids].float() * actor.arm_scale + actor.arm_offset
    delta = (student - obs["start_arm_angles"][half:]) / actor.arm_angle
    joints = torch.nn.functional.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none")
    expected = joints.mean(-1)
    still = obs["start_phase"][half:] == 1
    expected[still] = 0.75 * expected[still] + 0.25 * joints[still][:, wrist_ids].mean(-1)
    torch.testing.assert_close(actor._arm_loss, expected * actor.arm_weight * obs["arm_valid"][half:])
    assert cmd.direction_target and runner.policy_learner.critic.tail == 7
    torch.testing.assert_close(cmd.direction_ramp, cmd.direction_ramp.new_tensor(total / 500))
    assert torch.linalg.vector_norm(cmd.segment[row]).item() > 0.99
    assert batch["segment_origin"].shape == (batch_size, 2)
  aux = actor.auxiliary_loss()[half:]
  for supervised, loss in zip((True, has_ramp_reference), aux.chunk(2), strict=True):
    grads = torch.autograd.grad(loss.mean(), list(actor.encoders["velocity"].parameters()), retain_graph=True)
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().max() > 0 for g in grads) == supervised
  actor.start_counts.zero_()
  logs = runner.policy_learner.update([batch])
  assert all(torch.isfinite(value).all() for value in logs.values())
  runner._verify_first_update()
  if runner.cfg.velocity_encoder_only or runner.cfg.train_shared_decoder:
    parent = runner._load_initial("actor.pt")
    trainable = ("encoders.velocity.",)
    if runner.cfg.train_shared_decoder:
      trainable += ("decoder.",)
    for name, value in actor.state_dict().items():
      if not name.startswith((*trainable, "goal_normalizers.velocity.")):
        torch.testing.assert_close(value, parent[name], rtol=0, atol=0)
    assert all(p.requires_grad == n.startswith(trainable) for n, p in actor.named_parameters())
  assert actor.start_counts[0, 1] > 0
  assert bool(actor.start_counts[1, 1] > 0) == has_ramp_reference
  record = {
    "env": row, "gear_m_s": float(gear), "history_frames_at_command": 10,
    "columns": ["step", "phase", "valid", "vx", "vy", "wz", "demo_frame",
                "target_left_deg", "target_right_deg", "actual_left_deg", "actual_right_deg",
                "reference_left_deg", "reference_right_deg"],
    "phase_codes": {"1": "站立", "2": "加速"},
    "samples": seq.tolist(), "phase_counts": arm.report(actor.start_counts),
    "hold_steps": arm.hold, "ramp_steps": arm.ramp,
    "velocity_encoder_only": runner.cfg.velocity_encoder_only,
    "train_shared_decoder": runner.cfg.train_shared_decoder,
    "standing_wrist_fraction": actor.standing_wrist_fraction,
    "direction_ramp": float(cmd.direction_ramp) if cmd.direction_target else None,
    "update": {k: float(v) for k, v in logs.items()},
  }
  Path("起步验证序列.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
  print(f"小批量验证通过：{runner.env.num_envs} 个环境，抽查环境 {row}，目标 {gear.item():.2f} 米/秒。"
        f"有效站姿 {int(seq[:arm.hold,2].sum())}/{arm.hold}，有效加速 {int(seq[arm.hold:,2].sum())}/{arm.ramp}。"
        "发令时十帧连续，已核对两阶段手臂梯度和速度编码器更新。", flush=True)
