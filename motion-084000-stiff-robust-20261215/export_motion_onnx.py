"""导出方案 B 底座权重为标准 policy_motion.onnx（自动写入新 PD 刚度/阻尼与原 action_scale 元数据）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR / "src"))
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/official-upstream/mjlab_research/src")

import onnx
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_ACTION_SCALE
from supermimic.models import MultiEncoderAE
from supermimic.representations import PROPRIO_NOISE_HALF_WIDTHS, term_major_to_temporal
from supermimic.runners.exporter import _SingleEncoderOnnx, _export_module
from supermimic.tasks.robust_base import load_robust_base_cfg
from supermimic.tasks.task_spec import TaskSpec


G1_JOINT_NAMES = [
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


def _resolve_pd(design: dict) -> tuple[list[float], list[float], list[float]]:
  import re

  act_cfg = design["actuators"]
  kps, kds, scales = [], [], []
  for jname in G1_JOINT_NAMES:
    kp = kd = None
    for gname, g in act_cfg.items():
      if not isinstance(g, dict) or "joint_patterns" not in g:
        continue
      if any(re.fullmatch(pat, jname) for pat in g["joint_patterns"]):
        kp = float(g["stiffness"])
        kd = float(g["damping"])
        break
    if kp is None or kd is None:
      raise ValueError(f"Joint {jname} not matched in design.json actuators")
    sc = None
    for pat, val in G1_ACTION_SCALE.items():
      if re.fullmatch(pat, jname):
        sc = float(val)
        break
    assert sc is not None, f"Joint {jname} not matched in G1_ACTION_SCALE"
    kps.append(kp)
    kds.append(kd)
    scales.append(sc)
  return kps, kds, scales


class _DualInputMotionOnnx(torch.nn.Module):
  """与 Thor 真机 old_084000 完全一致的双输入 Motion ONNX 包装器：
  inputs:  history [1, 10, 93] (frame-major), goal [1, 640]
  outputs: actions [1, 29]
  """

  def __init__(self, actor: MultiEncoderAE) -> None:
    super().__init__()
    self.obs_normalizer = actor.obs_normalizer
    self.goal_normalizer = actor.goal_normalizers["motion"]
    self.encoder = actor.encoders["motion"]
    self.decoder = actor.decoder

  def forward(self, history: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    history_n = self.obs_normalizer(history).flatten(start_dim=1)
    goal_n = self.goal_normalizer(goal)
    z = torch.tanh(self.encoder(goal_n))
    return self.decoder(torch.cat([z, history_n], dim=-1))


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("ckpt_dir", type=Path, help="含 actor.pt 的保存点目录")
  parser.add_argument("--out", type=Path, default=None, help="输出 ONNX 路径（默认写到 ckpt_dir/policy_motion.onnx）")
  parser.add_argument("--design", type=Path, default=EXP_DIR / "design.json")
  parser.add_argument(
    "--format",
    choices=("dual", "single"),
    default="dual",
    help="dual: 与真机 old_084000 完全一致的双输入 (history[1,10,93], goal[1,640]); single: 单输入拼接 obs[1,1570]",
  )
  args = parser.parse_args()

  ckpt_dir = args.ckpt_dir.expanduser().resolve(strict=True)
  out_path = (args.out or (ckpt_dir / "policy_motion.onnx")).expanduser().resolve()
  design = load_robust_base_cfg(args.design)

  state = torch.load(ckpt_dir / "actor.pt", map_location="cpu", weights_only=True)
  task_specs = [
    TaskSpec(name="motion", goal_dim=640, extract_training_goal=lambda *a: None),
    TaskSpec(name="velocity", goal_dim=3, extract_training_goal=lambda *a: None),
  ]
  actor = MultiEncoderAE(
    obs_dim=93,
    action_dim=29,
    task_specs=task_specs,
    slot_mix={"motion": 1.0, "velocity": 0.0},
    latent_dim=32,
    hidden_dims=(2048, 1024, 512, 256),
    latent_bc_weight=0.1,
    history_length=10,
  )
  actor.load_state_dict(state)
  actor.eval()

  if args.format == "dual":
    wrapper = _DualInputMotionOnnx(actor).eval()
    dummy_history = torch.zeros((1, 10, 93), dtype=torch.float32)
    dummy_goal = torch.zeros((1, 640), dtype=torch.float32)
    _export_module(
      wrapper,
      (dummy_history, dummy_goal),
      ["history", "goal"],
      ["actions"],
      str(out_path.parent),
      out_path.name,
    )
    io_desc = "inputs=(history:[1,10,93], goal:[1,640]), output=(actions:[1,29])"
  else:
    term_widths = [3, 3, 29, 29, 29]
    single = _SingleEncoderOnnx(actor, "motion", term_widths).eval()
    dummy = torch.zeros((1, single.input_size), dtype=torch.float32)
    _export_module(single, (dummy,), ["obs"], ["actions"], str(out_path.parent), out_path.name)
    io_desc = f"input=(obs:[1,{single.input_size}]), output=(actions:[1,29])"

  # 附带新 PD 刚度/阻尼与 action_scale 元数据
  kps, kds, scales = _resolve_pd(design)
  model = onnx.load(str(out_path))
  meta = {
    "joint_names": ",".join(G1_JOINT_NAMES),
    "joint_stiffness": ",".join(f"{v:.6f}" for v in kps),
    "joint_damping": ",".join(f"{v:.6f}" for v in kds),
    "action_scale": ",".join(f"{v:.6f}" for v in scales),
    "robust_base_name": design.get("name", "motion-084000-stiff-robust"),
    "onnx_format": args.format,
  }
  for k, v in meta.items():
    p = model.metadata_props.add()
    p.key = k
    p.value = v
  onnx.save(model, str(out_path))
  print(f"[OK] 已导出 {out_path} ({io_desc})")


if __name__ == "__main__":
  main()
