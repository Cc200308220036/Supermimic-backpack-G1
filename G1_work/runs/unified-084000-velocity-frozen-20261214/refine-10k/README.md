# 单底座 `084000` 冻结解码器续训 10,000 轮（`refine-10k`）

- **起点**：`unified-084000-velocity-frozen-20261214/.../checkpoints/step-015000`（累计第 `99,000` 步，`velocity_critic.pt` 自动续载）
- **冻结保证**：继续启用 `--runner.velocity-encoder-only True`，全程冻结 `obs_normalizer`、`motion_encoder` 与 `shared_decoder`，`084000` 按键/动作分支零改动。
- **相对上一阶段的核心调整**：
  1. **允许自然轻触身体，专防高速撞击**：`hand_clearance` 保持 `weight=0.0 / margin=0.0`，将静态穿模惩罚进一步放轻至 `penetration_weight=0.02 / scale=20 mm`（轻擦几乎零惩罚），同时提高法向撞击速度惩罚至 `impact_weight=0.10 / margin=5 mm / vel_scale=0.35 m/s`（轻触零罚、高速猛撞重罚）；
  2. **强化动捕上肢参考对齐**：`arm_weight: 0.80 → 0.85`、`upper_body_pose_weight: 0.55 → 0.65`，让手臂更贴合真实动捕参考动作；
  3. **修复 `side_±0.30` 低档横移 & 拉回反相摆臂**：`long_direction_fraction` 调为 `forward 0.80 / side 0.08 / reverse 0.06 / diagonal 0.06`；`arm_swing_weight: 0.04 → 0.05`（死区 `9°`）、`sh_pitch_mean_max_deg: 14° → 10°`；
  4. **温和续训节拍**：`policy.lr: 1e-4 → 7e-5`、`seed=48`、共 `10,000` 轮、每 `2,000` 轮保存一次（`step-002000 ~ step-010000`，预计 ~1 小时 18 分钟）。

## 启动命令

```bash
bash /home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-velocity-frozen-20261214/refine-10k/start.sh
```

后台运行：

```bash
nohup bash /home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-velocity-frozen-20261214/refine-10k/start.sh > /dev/null 2>&1 &
```

查看日志：

```bash
tail -f /home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-velocity-frozen-20261214/refine-10k/train.log
```
