# 单底座 `084000` 全向侧移与倒走自然手臂短程精修（`refine-omni-arms-5k`）

- **起点**：`refine-toe-in-5k/.../checkpoints/step-001000`（累计第 `106,000` 步，已根治内八与 X 型腿、`slow MAE 0.0066`、抗推 `16.3°`）
- **冻结保证**：继续保持 `--runner.velocity-encoder-only True`，全程冻结 `shared_decoder`、`motion_encoder` 与 `obs_normalizer`，`084000` 按键/动作分支零改动。
- **针对侧移/倒走抬手怪异的 3 处改动**（全部向后兼容旧配置）：
  1. **精选 64 段全向自然垂臂教师池**（[omni_teacher_pool.json](omni_teacher_pool.json)）：36 段镜像成对 `Sideway_Walk`（`0.22~1.15 m/s`，`shp90 ≈ 11°~17°`）+ 28 段镜像成对 `Backward_Walk`（`-0.22~-1.15 m/s`，`shp90 ≈ 7°~11.5°`），在 `external_motion.py` 中常驻候选池，优先匹配并打通 `arm_teacher_valid = True`（激活 `arm_weight = 0.85` 14 关节教师模仿）；
  2. **放开全向平移上肢对称与防单臂高举护栏**（`upper_body.py`）：开启 `omni_sym_enabled = true`（让肩滚/腕/肩偏航/肘对称与 `sh_pitch_mean` 在侧移/倒走/斜走时同样生效）并启用 `omni_sh_pitch_weight = 0.18`（纯侧移单臂 `|shoulder_pitch| ≤ 20°`、倒走 `≤ 26°`）；
  3. **加厚侧移/倒走采样占比**：`long_direction_fraction` 调为 `forward 0.72 / side 0.14 / reverse 0.08 / diagonal 0.06`；同时完整保留去内八/去 X 型腿先验、轻触防猛撞与高速直立护栏。
- **训练节拍**：`lr = 5e-5`、`seed = 50`、共 `5,000` 轮、每 `1,000` 轮保存（`step-001000 ~ step-005000`，预计约 **42 分钟**）。

## 启动命令

```bash
bash /home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-velocity-frozen-20261214/refine-omni-arms-5k/start.sh
```

后台运行：

```bash
nohup bash /home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-velocity-frozen-20261214/refine-omni-arms-5k/start.sh > /dev/null 2>&1 &
```

查看日志：

```bash
tail -f /home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-velocity-frozen-20261214/refine-omni-arms-5k/train.log
```
