# 方案 B：基于 `084000` 热启动的「高刚度阻尼 + 抗外力/延迟/抖动」新一代底座

本目录为 **100% 独立隔离实验目录**：
- 完整复制了 `official-upstream/supermimic/src/supermimic` 到本目录 `src/supermimic`，所有改动均只发生在 `src/supermimic/` 内；
- **绝不修改** `official-upstream/supermimic`、`official-upstream/mjlab_research`、任何历史权重或正在运行的 `unified-084000-clean-omni-512-20261215` 训练。

## 核心改动（均汇总在 `design.json`）

1. **走/按兼顾甜点 PD 刚度与阻尼（锁定原 `G1_ACTION_SCALE` 以平滑热启动）**：
   - 肩 3 轴 + 肘：`kp 14.25 -> 28.0`，`kd 0.91 -> 2.3`；腕滚转：`kp 14.25 -> 20.0`，`kd 0.91 -> 1.6`；腕俯仰/偏航：`kp 16.78` 不变，`kd 1.07 -> 1.5`
   - 腰俯仰/滚转：`kp 28.50 -> 45.0`，`kd 1.81 -> 3.2`；腰偏航：`kp 40.18 -> 45.0`，`kd 2.56 -> 3.0`
   - 踝：`kp 28.50` 不变，`kd 1.81 -> 2.3`；髋/膝保持原值，保留自然迈步与甩臂弹性
2. **真机 Sim2Real DR**：
   - 动作延迟 `0 / 1 / 2` 拍（概率 `0.35 / 0.45 / 0.20`，对应 `0 / 20 / 40 ms`），物理环境与 `WorldModelEnv` 严格一致；
   - `kp` 随机化 `[0.88, 1.12]`，`kd` 随机化 `[0.85, 1.20]`；
   - 关节阻力随机化：肩肘 `[0.20, 0.95] Nm`、腕 `[0.05, 0.25] Nm`、腰腿 `[0.05, 0.35] Nm`；
   - 躯干/背包质量偏移 `[-0.8, 1.2] kg`，右臂连杆质量缩放 `[0.90, 1.15]`。
3. **低速/原地门控的右手持续推力 + 突然卸载（治按完腰猛俯仰、且不污染走路步态）**：
   - 仅在低速/原地参考片段（`ref_horiz_speed < 0.25 m/s`）以 45% 概率触发 `5–25 N` 持续推力（`0.4–1.8 s`）与突然撤力（`0.02–0.20 s`）；正常走/跑片段保持 **0 外力**、完全对称纯净；
   - `sim_ctx` 末尾扩列 `+3` 维归一化手端外力（`33 -> 36` 维，`wm` 和 `critic` 零初始化扩列，**`actor` 维度完全不变**）；`WorldModelLearner` 与 `WorldModelEnv` 支持逐拍时变外力展开。
4. **低速/原地门控的右臂独立轨迹增强 + 潜空间平滑**：
   - 仅在低速/原地片段（`ref_horiz_speed < 0.25 m/s`）以 35% 概率对右臂 7 轴参考叠加平滑随机偏移，并用 `motion.fk` 同步重算目标刚体位姿；正常走/跑片段保持 0 偏移；
   - `motion_encoder` 输出潜变量 `z` 在训练态注入 `std = 0.05` 高斯噪声，提升 `shared_decoder` 平滑性。
5. **可微抑振与静站腰部稳姿奖励**：
   - `action_rate_l2 = 0.18`、`action_acc_l2 = 0.05`（温和二阶平滑，杀高频抖动且不压平奔跑步幅）；
   - 静站腰部抑振门控收窄至 `ref_horiz_speed < 0.10 m/s`（只锁原地站立/按键，`0.15 m/s` 慢走即释放腰部随动），速度惩罚 `0.08`、姿态偏离惩罚 `0.15`。

## 启动步骤（等当前 5090 训练空闲后执行）

```bash
cd /home/jeir/cyw/SuperMimic_ws/motion-084000-stiff-robust-20261215

# Step 0（已提前运行生成好，若需重生成可再跑）：
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python prepare_init_ckpt.py

# Step 1：冻结 actor，单独预热 World Model（1,000 轮，约 15 分钟）
# 观察 train_step1_wm.log 中 Loss/state 稳定降到 < 0.01
./start_step1_wm_warmup.sh

# Step 2：加载 Step 1 产出的 step-001000，解冻联合微调（15,000 轮，每 2,500 轮保存，约 2.5~3 小时）
./start_step2_finetune.sh
# （也可显式指定 Step 1 权重路径：./start_step2_finetune.sh logs/SuperMimic-GenCoord-G1/<时间>/checkpoints/step-001000）
```

## 导出 ONNX（供 MuJoCo 压测与 Thor 部署）

```bash
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python export_motion_onnx.py \
  logs/SuperMimic-GenCoord-G1/<Step2时间>/checkpoints/step-015000
```

> **后续衔接全向速度**：Step 2 选出新冠军底座后，将 `unified-084000-clean-omni-512-20261215` 的思路复制为新目录（同样引用本目录的 `design.json` 刚度/阻尼），即可在 ~3.5 小时内把 `(512, 512, 256)` 全向速度编码器挂回新底座。
