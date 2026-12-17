"""将 motion-10frames-round-084000 (iter-083999) 适配为方案 B 热启动初始权重。

关键保证（只读原始权重，绝不改动任何历史文件）：
1. 校验 iter-083999/actor.pt 与 checkpoint_test/motion-10frames-round-084000/actor.pt SHA256 逐字节一致；
2. actor.pt 逐字节原样复制（obs_normalizer / goal_normalizers / encoders / decoder 零改动）；
3. world_model.pt 与 critic.pt 仅在输入层末尾零初始化扩列 +3 维（对应 hand_force 3D 外力 sim_ctx），
   sim_context.mean 追加 [0, 0, 0]、scale 追加 [max_force, max_force, max_force]；
   外力为 0 时初始输出与原 084000 数学逐位一致。
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import torch

EXP_DIR = Path(__file__).resolve().parent
DESIGN_PATH = EXP_DIR / "design.json"
OUT_CKPT = EXP_DIR / "init_ckpt_from_084000_b"

SRC_ITER_DIR = Path(
  "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-seed-backpack-ground-2cm-32000/"
  "official-motion-only-proprio10-encoder-fix-200000/checkpoints/iter-083999"
)
REF_084000_ACTOR = Path(
  "/home/jeir/cyw/SuperMimic_ws/checkpoint_test/motion-10frames-round-084000/actor.pt"
)


def sha256_file(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def main() -> None:
  design = json.loads(DESIGN_PATH.read_text(encoding="utf-8"))
  hf_enabled = bool(design.get("hand_force", {}).get("enabled", False))
  max_force = float(design.get("hand_force", {}).get("sim_ctx_max_force_n", 25.0))
  extra_ctx_dim = 3 if hf_enabled else 0

  src_actor = SRC_ITER_DIR / "actor.pt"
  src_critic = SRC_ITER_DIR / "critic.pt"
  src_wm = SRC_ITER_DIR / "world_model.pt"

  for p in (src_actor, src_critic, src_wm, REF_084000_ACTOR):
    if not p.is_file():
      raise FileNotFoundError(f"缺少必要源文件: {p}")

  h_iter = sha256_file(src_actor)
  h_ref = sha256_file(REF_084000_ACTOR)
  if h_iter != h_ref:
    raise RuntimeError(f"actor.pt SHA256 不一致: {h_iter} != {h_ref}")

  OUT_CKPT.mkdir(parents=True, exist_ok=True)
  shutil.copyfile(src_actor, OUT_CKPT / "actor.pt")
  assert sha256_file(OUT_CKPT / "actor.pt") == h_iter

  wm = torch.load(src_wm, map_location="cpu", weights_only=True)
  critic = torch.load(src_critic, map_location="cpu", weights_only=True)

  if extra_ctx_dim > 0:
    old_wm_w = wm["dynamics"]["mlp.0.weight"]
    if old_wm_w.shape[1] != 130:
      raise ValueError(f"预期 dynamics.mlp.0.weight 输入 130 维，实际为 {tuple(old_wm_w.shape)}")
    wm["dynamics"]["mlp.0.weight"] = torch.nn.functional.pad(old_wm_w, (0, extra_ctx_dim))

    old_mean = wm["sim_context"]["mean"]
    old_scale = wm["sim_context"]["scale"]
    if old_mean.shape != (33,) or old_scale.shape != (33,):
      raise ValueError(f"预期 sim_context 33 维，实际为 {tuple(old_mean.shape)}")
    wm["sim_context"]["mean"] = torch.cat(
      [old_mean, torch.zeros(extra_ctx_dim, dtype=old_mean.dtype)]
    )
    wm["sim_context"]["scale"] = torch.cat(
      [old_scale, torch.full((extra_ctx_dim,), max_force, dtype=old_scale.dtype)]
    )

    old_cr_w = critic["0.weight"]
    if old_cr_w.shape[1] != 771:
      raise ValueError(f"预期 critic.0.weight 输入 771 维，实际为 {tuple(old_cr_w.shape)}")
    critic["0.weight"] = torch.nn.functional.pad(old_cr_w, (0, extra_ctx_dim))

  torch.save(wm, OUT_CKPT / "world_model.pt")
  torch.save(critic, OUT_CKPT / "critic.pt")

  metadata = {
    "source_checkpoint": str(SRC_ITER_DIR),
    "actor_sha256": h_iter,
    "extra_sim_ctx_dim": extra_ctx_dim,
    "sim_ctx_total_dim": 33 + extra_ctx_dim,
    "hand_force_max_n": max_force if hf_enabled else 0.0,
    "design_file": str(DESIGN_PATH),
    "note": "方案 B 热启动初始点：actor 逐字节不变，dynamics 与 critic 仅零初始化扩列 +3 维 hand_force。",
  }
  (OUT_CKPT / "metadata.json").write_text(
    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
  )

  print(f"[OK] 已生成方案 B 初始权重: {OUT_CKPT}")
  print(f"     actor.pt SHA256 = {h_iter}")
  print(f"     dynamics.mlp.0.weight = {tuple(wm['dynamics']['mlp.0.weight'].shape)}")
  print(f"     sim_context.mean/scale = {tuple(wm['sim_context']['mean'].shape)}")
  print(f"     critic.0.weight = {tuple(critic['0.weight'].shape)}")


if __name__ == "__main__":
  main()
