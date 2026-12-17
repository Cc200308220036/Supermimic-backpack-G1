"""将 motion-10frames-round-084000 (iter-083999) 适配为 2A-v2 冻结解码器续训所需的初始检查点。

关键保证：
1. 校验 iter-083999/actor.pt 与 checkpoint_test/motion-10frames-round-084000/actor.pt 的 SHA256 完全一致；
2. actor.pt 中的 obs_normalizer、goal_normalizers、encoders.motion、decoder 全部逐比特保留（零改动）；
3. 仅将 motion-only 阶段未曾训练过的旧版 3 维输入 encoders.velocity 占位层替换为
   velocity_history_encoder=True 所需的 MLP(933 -> 256 -> 256 -> 32) 随机初始化权重；
4. 原样复制 iter-083999 的 world_model.pt 与 critic.pt，并补齐续训校验所需的 metadata.json。
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/official-upstream/supermimic/src")
from supermimic.models import build_mlp  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent
OUT_CKPT = EXP_DIR / "init_ckpt_from_084000"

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
    src_actor = SRC_ITER_DIR / "actor.pt"
    src_critic = SRC_ITER_DIR / "critic.pt"
    src_wm = SRC_ITER_DIR / "world_model.pt"

    for p in (src_actor, src_critic, src_wm, REF_084000_ACTOR):
        if not p.is_file():
            raise FileNotFoundError(f"缺少必要源文件: {p}")

    h_iter = sha256_file(src_actor)
    h_ref = sha256_file(REF_084000_ACTOR)
    if h_iter != h_ref:
        raise RuntimeError(
            f"iter-083999/actor.pt 与 checkpoint_test/motion-10frames-round-084000/actor.pt SHA256 不一致: "
            f"{h_iter} != {h_ref}"
        )

    OUT_CKPT.mkdir(parents=True, exist_ok=True)

    # 1. 复制 world_model.pt 与 critic.pt（维度与 2A-v2 环境完全一致）
    shutil.copyfile(src_wm, OUT_CKPT / "world_model.pt")
    shutil.copyfile(src_critic, OUT_CKPT / "critic.pt")

    # 2. 适配 actor.pt：逐比特保留动作编码器、共享解码器与归一化统计，仅替换未训练的 velocity encoder 占位层
    sd = torch.load(src_actor, map_location="cpu", weights_only=True)
    new_sd = {k: v for k, v in sd.items() if not k.startswith("encoders.velocity.")}

    torch.manual_seed(42)
    vel_encoder = build_mlp(3 + 10 * 93, (256, 256), output_dim=32)
    for k, v in vel_encoder.state_dict().items():
        new_sd[f"encoders.velocity.{k}"] = v

    # 断言保留键逐比特一致
    for k, v in sd.items():
        if not k.startswith("encoders.velocity."):
            assert torch.equal(new_sd[k], v), f"保留权重 {k} 发生变化！"

    torch.save(new_sd, OUT_CKPT / "actor.pt")

    # 3. 写入符合 _validate_continuation() 与 parent_history() 规范的 metadata.json
    metadata = {
        "initial_step": 0,
        "training_steps": 84000,
        "physical_control_steps": 84000 * 4096,
        "velocity_coordinates": "heading_xy_world_yaw",
        "training_mode": "velocity_distillation",
        "source_checkpoint": str(SRC_ITER_DIR),
        "source_actor_sha256": h_iter,
        "adaptation_note": (
            "基于 motion-10frames-round-084000 (iter-083999) 构建："
            "obs_normalizer / goal_normalizers / encoders.motion / decoder 与原 084000 逐比特一致，"
            "仅将未训练的 3 维 encoders.velocity 占位层替换为 933->256->256->32 历史条件速度编码器。"
        ),
        "runner": {
            "run_name": "official-motion-only-proprio10-encoder-fix-200000-round-084000",
            "representation": "gencoord",
            "actor_obs": "proprio",
            "history_length": 10,
            "velocity_distillation": True,
            "velocity_history_encoder": True,
            "latent_dim": 32,
            "actor_hidden_dims": [2048, 1024, 512, 256],
            "dynamics_hidden_dims": [2048, 2048, 2048],
            "max_iterations": 200000,
        },
        "training_history": [
            {
                "name": "official-motion-only-proprio10-encoder-fix-200000 (round-084000)",
                "parent": None,
                "checkpoint": str(OUT_CKPT),
                "initial_step": 0,
                "steps": 84000,
                "planned_steps": 200000,
                "total_steps": 84000,
                "commands": (
                    "129,296 段全量通用动作库（含 112 条按键动作）预训练动作底座；"
                    "适配为 10 帧历史速度编码器接口，用于冻结 shared_decoder 的单底座行走+按键统一验证。"
                ),
                "argv": None,
                "cwd": str(SRC_ITER_DIR),
                "evidence": f"iter-083999 actor.pt SHA256={h_iter}（与 checkpoint_test/motion-10frames-round-084000/actor.pt 一致）",
            }
        ],
    }
    (OUT_CKPT / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"[OK] 已生成初始检查点: {OUT_CKPT}")
    print(f"     源权重 SHA256 核验通过: {h_iter}")
    print(f"     新 velocity encoder 参数量: {sum(p.numel() for p in vel_encoder.parameters()):,}")


if __name__ == "__main__":
    main()
