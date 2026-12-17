# `unified-084000-clean-natural-512-20261216`：基于 `084000` 冻结底座的「自然拟人步态 + 柔臂 + 稳腰 + 全向零死区」512 干净重训（20,000 轮）

- **底座**：`motion-10frames-round-084000`（`iter-083999`，SHA256 逐字节核验通过，全程 `--runner.velocity-encoder-only True` 100% 冻结按键与通用动作分支）
- **速度编码器**：`MLP(512, 512, 256)`（`882,976` 参数，导出标准 `[1, 933] -> [1, 29]` ONNX）
- **轮数与保存**：`20,000` 轮（`lr=1e-4`, `seed=56`），每 `2,500` 轮保存共 8 个检查点（`step-002500` ～ `step-020000`，预计 ~2.5 小时）

## 四大核心配方融合

1. **自然稳腰（不锁死腰部摆动）**：
   - `stance_width_prior.min_width_m: 0.18 -> 0.155 m`：从质心动力学源头减少宽步企鹅晃腰（完整保留 `toe_in=0.35` / `knee_inward=0.25` 防内八与 X 腿）；
   - `SupportPoseReward` 新增 **3 轴腰部真人对齐（`waist_pose_weight = 0.30`）**，随实时步相与速度向真人走跑库对齐腰部动态；
   - 温和**速度自适应死区腰先验**：`waist_roll` 死区 `±5°`、`waist_yaw` 低速 `±6°`→高速 `±12°`（`w=0.08`），死区内零惩罚，只切掉夸张甩腰与歪腰；
   - `torso_roll_weight: 1.5 -> 2.8`、`torso_rate_weight: 0.05 -> 0.12`、`velocity_action_rate.waist = 0.45`、`full_body_weight = 0.22`。
2. **自然柔顺摆臂（取消静态肘盒，真人示范主导）**：
   - `elbow_weight = 0.0` + `sym_omni_only = true`：前走与奔跑零肘/肩/腕静态锁死，彻底释放自然反相屈肘；
   - 强化真人示范：`arm_weight = 1.25`、`upper_body_pose_weight = 0.75`、`velocity_action_rate.upper = 0.03`；
   - 温和防撞 `impact_weight = 0.04 (2 mm)`（避免前期把低速手臂吓成内扣端手）；
   - 柔和收边防变形：`max_outward = 15° (0.10)`、`max_shoulder_yaw = 14° (0.10)`、`sh_pitch_mean = [+3°, +12°] (0.12)`、`max_wrist_pitch = 7° (0.18)`、`hand_ori = 0.04`。
3. **全向零死区 + 自然垂顺全向臂（已验证 100% 生效）**：
   - `low_speed_precision` 覆盖前（`0.18`）/侧（`0.28`）/倒（`0.22`）；
   - 站姿起步加入 `30%` 低速侧移（`±0.15~±0.35`）+ `15%` 低速倒走（`-0.15~-0.30`）；
   - `forward=0.64, side=0.19, reverse=0.11, diagonal=0.06` + 64 段镜像 `omni_teacher_pool` + `omni_sh_pitch_weight = 0.18`。

## 启动命令

```bash
cd /home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-clean-natural-512-20261216 && ./start.sh
```
