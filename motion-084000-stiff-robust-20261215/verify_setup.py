"""Offline CPU verification suite for Option B isolated setup.

Runs entirely on CPU so it never touches GPU 0 (safe while other training runs).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR / "src"))
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/official-upstream/mjlab_research/src")

import torch
import tyro
import mjlab
import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_ACTION_SCALE
from mjlab.tasks.registry import load_env_cfg

import supermimic
import supermimic.tasks  # noqa: F401
from supermimic.models import MultiEncoderAE, build_mlp
from supermimic.scripts.train import TrainConfig
from supermimic.tasks.robust_base import (
  ActionDelayQueue,
  RightArmGoalAugmenter,
  WMHandForceSchedule,
  configure_robust_base_env,
  load_robust_base_cfg,
)
from supermimic.tasks.task_spec import TaskSpec
from supermimic.utils.tracking_reward import tracking_reward


def main() -> None:
  # 1. Verify isolated import path
  sm_file = Path(supermimic.__file__).resolve()
  assert str(sm_file).startswith(str(EXP_DIR / "src")), f"Imported wrong supermimic: {sm_file}"
  print(f"[PASS] 1. Isolated import verified: {sm_file}")

  # 2. Verify design.json & env_cfg actuator/DR configuration
  design = load_robust_base_cfg(EXP_DIR / "design.json")
  env_cfg = load_env_cfg("SuperMimic-GenCoord-G1", play=False)
  configure_robust_base_env(env_cfg, design)

  actuators = env_cfg.scene.entities["robot"].articulation.actuators
  assert len(actuators) == 8, f"Expected 8 actuator groups, got {len(actuators)}"
  by_pat = {a.target_names_expr[0]: (a.stiffness, a.damping) for a in actuators}
  assert by_pat[".*_shoulder_pitch_joint"] == (28.0, 2.3)
  assert by_pat["waist_pitch_joint"] == (45.0, 3.2)
  assert by_pat[".*_ankle_pitch_joint"][1] == 2.3
  assert env_cfg.actions["joint_pos"].scale == G1_ACTION_SCALE, "Action scale must stay identical to 084000!"
  for ev in ("foot_friction", "base_com", "encoder_bias", "pd_gains", "arm_joint_friction", "wrist_joint_friction", "waist_leg_joint_friction", "torso_mass_offset", "right_arm_mass_scale"):
    assert ev in env_cfg.events, f"Missing event {ev}"
  print("[PASS] 2. Env actuators (stiff/damped PD), locked G1_ACTION_SCALE, and all 9 DR events verified")

  # 3. Verify init_ckpt_from_084000_b equivalence to iter-083999 at zero hand force
  init_dir = EXP_DIR / "init_ckpt_from_084000_b"
  src_dir = Path(design["source_checkpoint"])
  wm_old = torch.load(src_dir / "world_model.pt", map_location="cpu", weights_only=True)
  wm_new = torch.load(init_dir / "world_model.pt", map_location="cpu", weights_only=True)
  cr_old = torch.load(src_dir / "critic.pt", map_location="cpu", weights_only=True)
  cr_new = torch.load(init_dir / "critic.pt", map_location="cpu", weights_only=True)

  mlp_old = build_mlp(130, (2048, 2048, 2048), 35).eval()
  mlp_new = build_mlp(133, (2048, 2048, 2048), 35).eval()
  mlp_old.load_state_dict({k.replace("mlp.", ""): v for k, v in wm_old["dynamics"].items() if k.startswith("mlp.")})
  mlp_new.load_state_dict({k.replace("mlp.", ""): v for k, v in wm_new["dynamics"].items() if k.startswith("mlp.")})
  x_old = torch.randn(4, 130)
  x_new = torch.cat([x_old, torch.zeros(4, 3)], dim=-1)
  with torch.no_grad():
    diff_wm = (mlp_old(x_old) - mlp_new(x_new)).abs().max().item()
  assert diff_wm == 0.0, f"WM zero-force mismatch: {diff_wm}"

  c_old = build_mlp(771, (256, 128), 1).eval()
  c_new = build_mlp(774, (256, 128), 1).eval()
  c_old.load_state_dict(cr_old)
  c_new.load_state_dict(cr_new)
  cx_old = torch.randn(4, 771)
  cx_new = torch.cat([cx_old, torch.zeros(4, 3)], dim=-1)
  with torch.no_grad():
    diff_cr = (c_old(cx_old) - c_new(cx_new)).abs().max().item()
  assert diff_cr == 0.0, f"Critic zero-force mismatch: {diff_cr}"
  print(f"[PASS] 3. Zero-force numerical equivalence verified (WM diff={diff_wm}, Critic diff={diff_cr})")

  # 4. Verify ActionDelayQueue (exact lags + autograd)
  q = ActionDelayQueue(6, 29, (0.35, 0.45, 0.20), "cpu")
  q.delay = torch.tensor([0, 0, 1, 1, 2, 2])
  a0 = torch.zeros(6, 29)
  q.reset_all(a0)
  q.delay = torch.tensor([0, 0, 1, 1, 2, 2])
  a1 = torch.full((6, 29), 1.0, requires_grad=True)
  a2 = torch.full((6, 29), 2.0, requires_grad=True)
  a3 = torch.full((6, 29), 3.0, requires_grad=True)
  o1 = q.step(a1)
  o2 = q.step(a2)
  o3 = q.step(a3)
  assert torch.allclose(o3[0], torch.full((29,), 3.0))
  assert torch.allclose(o3[2], torch.full((29,), 2.0))
  assert torch.allclose(o3[4], torch.full((29,), 1.0))
  (o1.sum() + o2.sum() + o3.sum()).backward()
  assert a1.grad is not None and a2.grad is not None and a3.grad is not None
  print("[PASS] 4. ActionDelayQueue lag 0/1/2 + BPTT autograd verified")

  # 5. Verify WMHandForceSchedule & RightArmGoalAugmenter with locomotion speed-gating
  sched = WMHandForceSchedule(design["hand_force"], "cpu")
  # First 16 envs standing (v=0.05), last 16 envs walking (v=0.80)
  speeds = torch.cat([torch.full((16,), 0.05), torch.full((16,), 0.80)])
  sched.reset(32, torch.zeros(32, 3), ref_horiz_speed=speeds)
  stand_vals = []
  walk_max = 0.0
  for _ in range(32):
    f = sched.current_norm()
    assert f.shape == (32, 3) and f.abs().max() <= 1.0 + 1e-6
    stand_vals.append(f[:16].abs().sum().item())
    walk_max = max(walk_max, f[16:].abs().max().item())
    sched.advance()
  assert max(stand_vals) > 0.0, "Expected non-zero hand forces on standing clips"
  assert walk_max == 0.0, f"Expected ZERO hand force on walking clips, got {walk_max}"

  jnames = [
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
  limits = torch.stack([torch.full((29,), -2.0), torch.full((29,), 2.0)], dim=-1)
  aug = RightArmGoalAugmenter(design["right_arm_aug"], jnames, limits, 0.02, "cpu")
  aug.reset(32, ref_horiz_speed=speeds)
  aug.advance()
  rq, rdq = aug.augment_frame(torch.zeros(32, 29), torch.zeros(32, 29))
  assert torch.all(rq[:, :22] == 0.0), "Non-right-arm joints must be untouched"
  assert rq[:16, 22:].abs().max() > 0.0, "Expected non-zero right-arm aug on standing clips"
  assert torch.all(rq[16:, :] == 0.0), "Expected ZERO right-arm aug on walking clips"
  wmg, actg = aug.augment_goal_content(torch.zeros(32, 670), torch.zeros(32, 640), 29)
  assert torch.allclose(wmg[:, :580], actg[:, :580])
  print("[PASS] 5. Speed-gated WMHandForceSchedule & RightArmGoalAugmenter verified (standing active, walking strictly 0)")

  # 6. Verify tracking_reward with 2nd-order action_acc & calm waist penalties
  B, NB = 8, 14
  aux = torch.cat([torch.zeros(B, 3), torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(B, 1)], dim=-1)
  ppos = torch.zeros(B, NB, 3)
  prot = torch.eye(3).view(1, 1, 3, 3).repeat(B, NB, 1, 1)
  plv = torch.zeros(B, NB, 3)
  pav = torch.zeros(B, NB, 3)
  tq = torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 4).repeat(B, NB, 1)
  jstate = torch.randn(B, 58, requires_grad=True)
  act = torch.randn(B, 29, requires_grad=True)
  lact = torch.randn(B, 29)
  plact = torch.randn(B, 29)
  rew = tracking_reward(
    aux, ppos, prot, plv, pav, jstate, act, lact,
    ppos, tq, plv, pav, limits, 0.02,
    prev_last_action=plact,
    action_rate_weight=0.22,
    action_acc_weight=0.08,
    ref_joint_pos=torch.zeros(B, 29),
    ref_joint_vel=torch.zeros(B, 29),
    waist_calm_vel_weight=0.08,
    waist_calm_pos_weight=0.15,
  )
  assert rew.shape == (B,) and torch.isfinite(rew).all()
  rew.sum().backward()
  assert act.grad is not None and torch.isfinite(act.grad).all()
  assert jstate.grad is not None and torch.isfinite(jstate.grad).all()
  print("[PASS] 6. Differentiable tracking_reward (action_acc + calm waist) verified")

  # 7. Verify MultiEncoderAE latent_noise_std train vs eval behavior
  specs = [
    TaskSpec(name="motion", goal_dim=640, extract_training_goal=lambda *a: None),
    TaskSpec(name="velocity", goal_dim=3, extract_training_goal=lambda *a: None),
  ]
  actor = MultiEncoderAE(93, 29, specs, {"motion": 1.0, "velocity": 0.0}, 32, (2048, 1024, 512, 256), 0.1, 10)
  actor.load_state_dict(torch.load(init_dir / "actor.pt", map_location="cpu", weights_only=True))
  actor.latent_noise_std = 0.05
  from tensordict import TensorDict
  td = TensorDict({"history": torch.randn(2, 10, 93), "goal_motion": torch.randn(2, 640)}, batch_size=[2])
  actor.eval()
  with torch.no_grad():
    y1 = actor(td)
    y2 = actor(td)
  assert torch.equal(y1, y2), "Eval mode must be deterministic!"
  actor.train()
  y3 = actor(td)
  y4 = actor(td)
  assert not torch.equal(y3, y4), "Train mode with latent_noise_std>0 should add noise!"
  print("[PASS] 7. MultiEncoderAE actor.pt load + latent noise train/eval behavior verified")

  # 8. Verify CLI argument parsing for Step 1 and Step 2 scripts
  for name, extra in [
    ("Step 1", ["--runner.wm-only", "True", "--runner.max-iterations", "1000", "--runner.save-interval", "500"]),
    ("Step 2", ["--runner.wm-only", "False", "--runner.max-iterations", "15000", "--runner.save-interval", "2500", "--runner.policy.lr", "0.00005"]),
  ]:
    cli_args = [
      "--motion-warmstart", str(init_dir),
      "--robust-base-config", str(EXP_DIR / "design.json"),
      "--robot-xml", "/home/jeir/cyw/SuperMimic_ws/g1_backpack_mjlab/xmls/g1.xml",
      "--motion-file", "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-seed-backpack-ground-2cm-32000/data/packed",
      "--device", "cuda:0",
      "--num-envs", "4096",
      "--env.seed", "61",
      "--runner.sampling-mode", "return",
      "--runner.actor-obs", "proprio",
      "--runner.history-length", "10",
      "--runner.slot-mix.motion", "1.0",
      "--runner.slot-mix.velocity", "0.0",
      "--runner.motion-adam", "True",
      "--runner.motion-cosine-lr", "True",
      *extra,
    ]
    parsed = tyro.cli(
      TrainConfig,
      args=cli_args,
      default=TrainConfig.from_task("SuperMimic-GenCoord-G1"),
      config=mjlab.TYRO_FLAGS,
    )
    assert parsed.motion_warmstart == str(init_dir)
    assert parsed.robust_base_config == str(EXP_DIR / "design.json")
  print("[PASS] 8. Tyro CLI parsing for Step 1 & Step 2 launch scripts verified")
  print("\nALL OFFLINE VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
  main()
