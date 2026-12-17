# 单底座“行走 + 按键”低成本验证实验（基于 `motion-10frames-round-084000`）

本目录用于验证：**不重训 Stage 1**，直接以具备成熟按键能力的 `motion-10frames-round-084000`（原训练检查点 `iter-083999`）为底座，全程冻结 `obs_normalizer`、`motion_encoder` 与 `shared_decoder`（`--runner.velocity-encoder-only True`），沿用 `stage2a-v2-relaxed-arms` 的 15,000 轮配方从零训练一个 10 帧历史条件 `velocity_encoder`。

## 目录内容

- `prepare_init_ckpt.py`：从 `iter-083999` 生成 `init_ckpt_from_084000/` 的可复现脚本（已执行并校验通过）：
  - `obs_normalizer`、`goal_normalizers`、`encoders.motion`、`decoder` 与 `checkpoint_test/motion-10frames-round-084000/actor.pt` 逐比特一致；
  - 仅将 `084000`（motion-only 训练）中未使用的 3 维输入 `encoders.velocity` 占位层替换为 `MLP(933 -> 256 -> 256 -> 32)`；
  - 完整复制 `world_model.pt`、`critic.pt` 并补齐 `metadata.json`。
- `init_ckpt_from_084000/`：已生成并校验好的初始检查点。
- `run-design.json`：完整继承 `stage2a-v2-relaxed-arms/run-design.json` 的奖励、先验与采样配置。
- `start.sh`：训练启动脚本（默认 15,000 轮，每 2,500 轮保存一次 checkpoint 与 `policy_velocity.onnx`，预计单卡 5090 约 2.5 小时）。

## 启动训练

```bash
bash /home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-velocity-frozen-20261214/start.sh
```

后台运行（推荐，防止断连中断）：

```bash
nohup bash /home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-velocity-frozen-20261214/start.sh > /dev/null 2>&1 &
```

查看日志：

```bash
tail -f /home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-velocity-frozen-20261214/train.log
```

## 训练后验证要点

1. **按键/动作分支零退化保证**：训练首轮更新时框架会自动执行 `atol=0, rtol=0` 断言，确保 `motion` 分支与 `shared_decoder` 输出与 `084000` 完全一致；因此训完后同一份 `actor.pt` 既保留 `084000` 的全部按键与动作跟踪能力（兼容 `G1_work/button_deployment` 和 `button_latent_rl`），又新增了 `policy_velocity.onnx` 全速域速度控制能力。
2. **速度控制能力评估**：检查 `logs/SuperMimic-GenCoord-G1/<时间戳>/checkpoints/step-002500 ~ step-015000` 中的 `policy_velocity.onnx`，对照 `2A-v2` 的开环/压测/碰撞指标。
