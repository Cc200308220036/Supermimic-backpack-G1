# `refine-fluid-arms-lowside-5k`：基于 `step-017500` 的 5,000 轮柔顺摆臂 + 消侧移死区定向精修

- **起点权重**：`unified-084000-clean-omni-512-20261215/.../checkpoints/step-017500`（`31/30` 高停稳、12/12 全向全停稳、200Hz 轻擦峰值仅 `2.4~10.7 N`、无内八/X 腿）
- **冻结保护**：全程 `--runner.velocity-encoder-only True`，`084000` 按键/动作分支 100% 逐字节冻结，`velocity_encoder = MLP(512, 512, 256)`
- **轮数与保存**：5,000 轮（`lr=5e-5`，`seed=53`），每 1,000 轮保存（共 5 个检查点：`step-001000` ～ `step-005000`，预计 ~35 分钟）

## 两大核心改进

1. **走/跑手臂去僵硬**：
   - `upper_body_prior.sym_omni_only = true`：瞬时左右对称惩罚（`elbow_sym` / `shoulder_yaw_sym` / `symmetry`）**仅在站立/侧移/倒走/斜走生效**，前走与奔跑彻底释放左右肘反相屈伸与自然摆臂；
   - `walk_elbow` 从 `[32°, 53°]` 放宽至 **`[22°, 62°]`**；
   - `max_shoulder_yaw_deg` 从 `28°` 收紧至 **`15°`**（`w=0.10`），解开 `[-25°, +34°]` 双肩内扣夹紧；
   - `sh_pitch_mean` 从 `[-4°, +10°]` 调整至 **`[+2°, +12°]`**（`w=0.10`），消除端在身前的 `-10°` 僵直前伸；
   - `max_wrist_pitch_deg = 10°`（`w=0.14`）+ `hand_ori_weight = 0.04`，消除 `+17°~+20°` 手腕勾曲；
   - `velocity_action_rate.upper` 从 `0.06` 降至 **`0.03`**，`arm_aux` 从 `0.85` 提至 **`1.15`**，`arm_swing_gain = 1.25 / deadzone = 6°`，由真人走跑示范主导自然摆臂动态。
2. **根治 `±0.15 / ±0.20 / ±0.25 m/s` 侧移与倒走起步死区**：
   - `low_speed_precision` 扩展至全向低速：`max_side_vy_m_s = 0.40 (side_weight = 0.28)`、`max_rev_vx_m_s = 0.40 (rev_weight = 0.22)`，打破原地不动拿 85% 奖励的局部最优；
   - `standing_start_comparison` 加入 **`35%` 低速侧移（`±0.15~±0.35`）+ `15%` 低速倒走（`-0.15~-0.30`）**，从真实部署站姿直接练习破静起步；
   - 加厚全向长程采样：`forward=0.56, side=0.24, reverse=0.14, diagonal=0.06`。

## 启动命令

```bash
cd /home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-clean-omni-512-20261215/refine-fluid-arms-lowside-5k && ./start.sh
```
