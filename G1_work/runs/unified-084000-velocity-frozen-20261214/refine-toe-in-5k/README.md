# 单底座 `084000` 冻结解码器去内八与 X 型腿短程精修（`refine-toe-in-5k`）

- **起点**：`refine-10k/.../checkpoints/step-006000`（累计第 `105,000` 步，`12/12` 全向全停稳、`slow MAE 0.0109`、`0.0 N` 长直行接触）
- **冻结保证**：继续保持 `--runner.velocity-encoder-only True`，全程冻结 `shared_decoder`、`motion_encoder` 与 `obs_normalizer`，`084000` 按键/动作分支零改动。
- **方案 B 核心改动**（代码增量位于 `supermimic/tasks/stance_width.py`，默认权重 `0.0` 100% 向后兼容）：
  1. **定向防内八**：`toe_in_weight = 0.35`、`max_toe_in_deg = 2.0°`、`toe_in_scale_rad = 0.10`（同时约束 `hip_yaw` 与 `foot_yaw` 的内八方向，仍允许 `≤ 10°` 的自然微外八）；
  2. **防膝盖内扣（X 型腿）**：`knee_inward_weight = 0.25`、`max_knee_inward_m = 0.015 m`、`knee_inward_scale_m = 0.025 m`（把 `k-f = -4.2 ~ -4.8 cm` 拉回笔直 `~0 cm`）；
  3. **收紧髋内收 & 缩窄外八上限**：`adduction_weight: 0.08 → 0.18`、`max_adduction_deg: 5.0° → 2.5°`；`max_hip_yaw_deg: 14° → 10°`、`max_foot_yaw_deg: 15° → 10°`；
  4. **短程温和节拍**：`policy.lr = 5e-5`、`seed = 49`、共 `5,000` 轮、每 `1,000` 轮保存（`step-001000 ~ step-005000`，预计 ~39 分钟）。

## 启动命令

```bash
bash /home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-velocity-frozen-20261214/refine-toe-in-5k/start.sh
```

后台运行：

```bash
nohup bash /home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-velocity-frozen-20261214/refine-toe-in-5k/start.sh > /dev/null 2>&1 &
```

查看日志：

```bash
tail -f /home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-velocity-frozen-20261214/refine-toe-in-5k/train.log
```
